"""Export the optimized static FP32 GRE-Net streaming graph.

Key graph optimizations (pure FP32, mathematically equivalent to StreamMPNet):
- Pure 2D-GEMM [F, C] Unfold-Stack encoder, decoder, and output heads (zero Conv2d,
  zero CPU NCHWc Reorder nodes, folded beta=3.0 scaling, zero-transpose upsampling).
- Unified 705-channel streaming RMS norm power ring [1, 99, 705] summed in a single
  GEMV with one shared scalar inverse denominator and [1, 80] @ [80, 64] reduction.
- Ring-buffered FIFO delay lines for dilated dense caches (D=2, 4, 8) indexed by a
  modulo-8 slot counter packed into ts_attn_count[1], avoiding 4.5 MB/frame copies.
- Batched Time-GRU recurrent projection ([8, 101, 96] @ [8, 96, 288]) with zero
  Squeeze/Unsqueeze slicing; flat 2D [101, 96] projected Time-CFFN histories.
- 2D [404, 100] Time-Attention BiasSoftmax with external K/V rings; fused
  com.microsoft.MultiHeadAttention for frequency attention, 46 fused
  com.microsoft.SkipSimplifiedLayerNormalization nodes, and zero-transpose BiGRUs.
- Degree-9 minimax phase_angle polynomial and rational cos/sin complex spectrum.
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import onnx
import torch
import torch.nn.functional as F
from onnx import numpy_helper
from onnxsim import simplify
from torch import nn

from optimize_attention import fuse_frequency_attention, fuse_skip_rms_norm, strip_batch1_gru_transposes


MODEL_FILENAME = "stream.onnx"
ENC_NORM_COUNT = 6
DEC_NORM_COUNT = 5
ANG_EPS = 1e-7  # hard-coded by CFWiseComplexRMSNorm.forward_stream

# 29-input / 30-output state signature (shared by StaticStream.forward and VoiceBox runners).
CACHE_NAMES = (
    *(f"enc_cache_{i}" for i in range(1, 5)),
    *(f"dec_cache_{i}" for i in range(1, 5)),
    *(f"ts_k_cache_{i}" for i in range(1, 5)),
    *(f"ts_v_cache_{i}" for i in range(1, 5)),
    "ts_attn_count",
    "ts_gru_cache",
    *(f"ts_ang_in_history_{i}" for i in range(1, 5)),
    *(f"ts_ang_mid_history_{i}" for i in range(1, 5)),
    "norm_power_cache",
)
# Ring buffer cache indices (output emitted as `{name}_frame`, updated externally in-place).
RING_CACHE_INDICES = (1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 26)


def _compute_atan_minimax_deg9():
    t = math.tan(math.pi / 8)
    u = np.linspace(1e-7, t, 20000, dtype=np.float64)
    y = np.arctan(u) / u
    x = u * u
    vandermonde = np.vstack([x**k for k in range(5)]).T
    weights = np.ones_like(u)
    for _ in range(15):
        coeffs = np.linalg.lstsq(vandermonde * weights[:, None], y * weights, rcond=None)[0]
        err = np.abs((vandermonde @ coeffs - y) * u)
        weights = np.maximum(err, 1e-12) ** 0.5
    max_err = np.max(np.abs((vandermonde @ coeffs - y) * u))
    if max_err >= 1e-7:
        raise RuntimeError(f"atan minimax fit error too large: {max_err}")
    return [float(c) for c in coeffs]


_ATAN_COEFFS = _compute_atan_minimax_deg9()


def phase_angle(y, x):
    # Range reduction bounds |z| <= tan(pi/8); degree-9 minimax polynomial stays below 1e-7 rad.
    # (ONNX Runtime's CUDA EP has no Atan kernel, so the polynomial stays.)
    ax, ay = x.abs(), y.abs()
    high = torch.maximum(ax, ay)
    ratio = torch.minimum(ax, ay) / torch.where(high > 0, high, 1.0)
    reduce = ratio > math.tan(math.pi / 8)
    z = torch.where(reduce, (ratio - 1.0) / (ratio + 1.0), ratio)
    zz = z * z
    poly = _ATAN_COEFFS[4]
    for coeff in (_ATAN_COEFFS[3], _ATAN_COEFFS[2], _ATAN_COEFFS[1], _ATAN_COEFFS[0]):
        poly = coeff + zz * poly
    angle = z * poly + torch.where(reduce, math.pi / 4, 0.0)
    angle = torch.where(ay > ax, math.pi / 2 - angle, angle)
    angle = torch.where(x < 0, math.pi - angle, angle)
    return torch.where(y < 0, -angle, angle)


def complex_weights(real, imag):
    # (Wr + i Wi)(xr + i xi) as a real block matrix.
    return torch.cat((torch.cat((real, -imag), dim=1), torch.cat((imag, real), dim=1)), dim=0)


def _angle_permutation(layer_index, ang_in):
    # Canonical columns are [all cos | all sin] ordered newest to oldest; the
    # incremental skip keeps [cos_i, sin_i, cos_{i-1}, sin_{i-1}, ...].
    per_level = ang_in // (layer_index + 1)
    cos = {level: list(range(level * per_level, (level + 1) * per_level)) for level in range(layer_index + 1)}
    sin = {level: [ang_in + index for index in cos[level]] for level in range(layer_index + 1)}
    layout = []
    for level in range(layer_index, -1, -1):
        layout += cos[level] + sin[level]
    canonical = []
    for level in range(layer_index, -1, -1):
        canonical += cos[level]
    for level in range(layer_index, -1, -1):
        canonical += sin[level]
    return torch.tensor([canonical.index(index) for index in layout], dtype=torch.long)


def _conv1x3_to_unfold_stack_weight(weight_4d, channels_per_level):
    cout, cin, _, kw = weight_4d.shape
    levels = cin // channels_per_level
    return weight_4d.squeeze(2).reshape(cout, levels, channels_per_level, kw).permute(0, 1, 3, 2).reshape(cout, -1).contiguous()


def _conv1x3_to_gemm_weight(weight_4d):
    return weight_4d.squeeze(2).permute(0, 2, 1).reshape(weight_4d.size(0), -1).contiguous()


def pad_unfold3(x):
    xp = F.pad(x, (0, 0, 1, 1))
    f = x.size(0)
    return torch.cat((xp[0:f], x, xp[2 : f + 2]), dim=1)


class PackedAttention(nn.Module):
    """Lay out the checkpoint's projections in head order once at export time."""

    def __init__(self, att):
        super().__init__()
        self.num_heads = att.num_heads

        def pack(ang, amp, output=False):
            weight = torch.block_diag(complex_weights(ang.weight_r, ang.weight_i), amp.weight)
            if output:
                weight = weight.T
            axis = 1 if output else 0
            sizes = (ang.weight_r.size(axis), ang.weight_i.size(axis), amp.weight.size(axis))
            parts = [w.reshape(att.num_heads, -1, weight.size(1)) for w in weight.split(sizes)]
            packed = torch.cat(parts, dim=1).reshape_as(weight)
            return (packed.T if output else packed).contiguous().detach()

        qkv = [pack(getattr(att, f"to_{part}_ang"), getattr(att, f"to_{part}_amp")) for part in ("q", "k", "v")]
        packed = torch.cat(qkv)
        self.projection_size = qkv[0].size(0)
        scale = (self.projection_size // self.num_heads) ** -0.5
        # Fold the attention scale into the query rows so the graph needs no Mul.
        packed[: self.projection_size] *= scale
        self.register_buffer("qkv", packed)
        self.register_buffer("out", pack(att.to_out_ang, att.to_out_amp, output=True))
        bias = att.to_out_amp.bias.detach()
        self.register_buffer("out_bias", F.pad(bias, (2 * att.to_out_ang.out_features, 0)))


class SeqNormPair(nn.Module):
    """Parameters for normalizing packed complex features and amplitude independently."""

    def __init__(self, cnorm, norm):
        super().__init__()
        self.angle_eps = cnorm.eps * 0.5
        self.amp_eps = norm.eps
        self.register_buffer("angle_scale", cnorm.gamma.detach().repeat(2) / math.sqrt(2))
        self.register_buffer("amp_scale", norm.g.detach())


class FCStreamNorm(nn.Module):
    """Zero-Conv [F, 80] streaming RMS norm with [1, 80] @ [80, 64] power reduction."""

    def __init__(self, norm_ang, norm_amp, f_bins):
        super().__init__()
        self.ang_c = norm_ang.gain_matrix.size(1)
        self.amp_c = norm_amp.gain_matrix.size(1)
        eps = torch.cat((torch.full((1, self.ang_c), ANG_EPS), torch.full((1, self.amp_c), float(norm_amp.eps))), dim=1)
        self.register_buffer("eps", eps)
        self.register_buffer("mean_vec", torch.full((1, f_bins), 1.0 / f_bins))
        p_mat = torch.zeros(2 * self.ang_c + self.amp_c, self.ang_c + self.amp_c)
        for j in range(self.ang_c):
            p_mat[j, j] = 1.0
            p_mat[self.ang_c + j, j] = 1.0
        for j in range(self.amp_c):
            p_mat[2 * self.ang_c + j, self.ang_c + j] = 1.0
        self.register_buffer("p_mat", p_mat.contiguous())
        self.register_buffer("ang_gain", norm_ang.gain_matrix.detach().reshape(self.ang_c, f_bins).T.contiguous())
        self.register_buffer("amp_gain", norm_amp.gain_matrix.detach().reshape(1, self.amp_c).contiguous())
        self.register_buffer("amp_bias", norm_amp.bias_matrix.detach().reshape(1, self.amp_c).contiguous())
        self.min_mean_eps = 1.0 / (float(norm_amp.max_gain) ** 2)

    def forward(self, present, hist_sum_plus_prior, inv_denom):
        power_raw = torch.matmul(torch.matmul(self.mean_vec, present * present), self.p_mat)
        mean_eps = (hist_sum_plus_prior + power_raw) * inv_denom + self.eps
        gain = torch.reciprocal(torch.sqrt(torch.clamp(mean_eps, min=self.min_mean_eps)))
        gain_ang, gain_amp = gain.split((self.ang_c, self.amp_c), dim=1)
        real, imag, amp_raw = present.split((self.ang_c, self.ang_c, self.amp_c), dim=1)
        ag = gain_ang * self.ang_gain
        return real * ag, imag * ag, amp_raw * (gain_amp * self.amp_gain) + self.amp_bias, power_raw


def load_stream(source):
    sys.path.insert(0, str(source.resolve()))
    from models import model

    directory = source / "cp_model_casual_whamr"
    cfg = SimpleNamespace(**json.loads((directory / "config.json").read_text()))
    stream = model.StreamMPNet(cfg).eval()
    weights = torch.load(directory / "g_00515000", map_location="cpu", weights_only=True)["generator"]
    target = stream.mpnet.state_dict()
    for name, tensor in weights.items():
        if name in target and "ang_ffn.deconv1d" in name and tensor.ndim + 1 == target[name].ndim:
            weights[name] = tensor.unsqueeze(-2)
    stream.mpnet.load_state_dict(weights, strict=True)
    return stream


def _prepare_frequency_ffn(ffn):
    real, imag = ffn.deconv1d.conv_re, ffn.deconv1d.conv_im
    if ffn.conv1d_shift != 1 or ffn.diff_ks != real.kernel_size[-1] - 1:
        raise ValueError("The frequency FFN export requires unit stride and a kernel-width crop")
    weight = complex_weights(real.weight.transpose(0, 1), imag.weight.transpose(0, 1))
    return weight.detach().flip(-1).contiguous()


def _extract_dense_block_params(dense_block, f_bins):
    norms = nn.ModuleList()
    ang_w, amp_w, amp_b = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
    a2g_w, a2g_b, s_a2g = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
    g2a_w, g2a_b, s_g2a = nn.ParameterList(), nn.ParameterList(), nn.ParameterList()

    for idx, (_, layer) in enumerate(dense_block.dense_block):
        norms.append(FCStreamNorm(layer.norm_ang, layer.norm_amp, f_bins))
        ang_full = complex_weights(layer.conv_ang.conv_re.weight.detach(), layer.conv_ang.conv_im.weight.detach())
        aw = torch.cat((ang_full[:, :, 1:], ang_full[:, :, :1]), dim=0)
        aw = aw[:, _angle_permutation(idx, layer.ang_in_chn)].contiguous()
        mw = torch.cat((layer.conv_amp.weight[:, :, 1:], layer.conv_amp.weight[:, :, :1]), dim=0).detach().clone()
        if idx > 0:
            # Fold previous layer's learnable sigmoid beta=3.0 into subsequent input weights.
            beta_prev = float(dense_block.dense_block[idx - 1][1].act_amp2ang.beta)
            aw[:, : 32 * idx] *= beta_prev
            mw[:, : 48 * idx] *= float(dense_block.dense_block[idx - 1][1].act_ang2amp.beta)
        ang_w.append(nn.Parameter(_conv1x3_to_unfold_stack_weight(aw, 32), requires_grad=False))
        amp_w.append(nn.Parameter(_conv1x3_to_unfold_stack_weight(mw, 48), requires_grad=False))
        mb = torch.cat((layer.conv_amp.bias.detach(), torch.zeros(layer.amp_out_chn)))
        amp_b.append(nn.Parameter(mb, requires_grad=False))
        a2g_w.append(nn.Parameter(layer.pconv_amp2ang.weight.detach().reshape(16, 48), requires_grad=False))
        a2g_b.append(nn.Parameter(layer.pconv_amp2ang.bias.detach(), requires_grad=False))
        s_a2g.append(nn.Parameter(layer.act_amp2ang.slope.detach().reshape(16, f_bins).T.contiguous(), requires_grad=False))
        g2a_w.append(nn.Parameter(layer.pconv_ang2amp.weight.detach().reshape(48, 16), requires_grad=False))
        g2a_b.append(nn.Parameter(layer.pconv_ang2amp.bias.detach(), requires_grad=False))
        s_g2a.append(nn.Parameter(layer.act_ang2amp.slope.detach().reshape(48, f_bins).T.contiguous(), requires_grad=False))

    return norms, ang_w, amp_w, amp_b, a2g_w, a2g_b, s_a2g, g2a_w, g2a_b, s_g2a


class StaticStream(nn.Module):
    def __init__(self, stream):
        super().__init__()
        stream.fuse_inference_kernels()
        self.net = stream.mpnet
        net = self.net

        norm_amp0 = net.dense_encoder.dense_conv_1.norm_amp
        self.prior_gain = float(norm_amp0._prior_power) * float(norm_amp0._prior_count)
        self.prior_denom = 1.0 + float(norm_amp0._prior_count)
        self.min_mean_eps = 1.0 / (float(norm_amp0.max_gain) ** 2)
        self.input_rms_eps = float(net.input_rms.eps)
        self.register_buffer("ones_1_99", torch.ones(1, 99))
        self.register_buffer("mean_vec_201", torch.full((1, 201), 1.0 / 201.0))

        # Unified 705-channel norm power bank: [enc 6*64=384 | dec 5*64=320 | input_rms 1]
        p_off_layer = torch.cat((torch.full((1, 16), 1e-9), torch.zeros(1, 48)), dim=1)
        all_off = torch.cat((
            p_off_layer.repeat(ENC_NORM_COUNT, 1).reshape(1, 384),
            p_off_layer.repeat(DEC_NORM_COUNT, 1).reshape(1, 320),
            torch.zeros(1, 1),
        ), dim=1).contiguous()
        self.register_buffer("all_power_add", all_off)
        self.register_buffer("all_prior_plus_off", all_off + self.prior_gain)

        # Encoder Head
        eh = net.dense_encoder.dense_conv_1
        eh_ang_w = complex_weights(eh.conv_ang.conv_re.weight.detach(), eh.conv_ang.conv_im.weight.detach())
        self.head_ang_w = nn.Parameter(eh_ang_w.reshape(32, 2).contiguous(), requires_grad=False)
        self.head_amp_w = nn.Parameter(eh.conv_amp.weight.detach().reshape(48, 1).contiguous(), requires_grad=False)
        self.head_amp_b = nn.Parameter(eh.conv_amp.bias.detach(), requires_grad=False)
        self.head_norm = FCStreamNorm(eh.norm_ang, eh.norm_amp, 201)

        # Encoder DenseBlock
        (
            self.enc_norms, self.enc_ang_w, self.enc_amp_w, self.enc_amp_b,
            self.enc_a2g_w, self.enc_a2g_b, self.enc_s_a2g,
            self.enc_g2a_w, self.enc_g2a_b, self.enc_s_g2a,
        ) = _extract_dense_block_params(net.dense_encoder.dense_block, 201)

        # Encoder Tail (fold dense_encoder's last beta=3.0 into tail input weights)
        et = net.dense_encoder.dense_conv_3
        enc_last = net.dense_encoder.dense_block.dense_block[-1][1]
        et_ang_w = complex_weights(et.conv_ang.conv_re.weight.detach(), et.conv_ang.conv_im.weight.detach())
        self.tail_ang_w = nn.Parameter(_conv1x3_to_gemm_weight(et_ang_w * float(enc_last.act_amp2ang.beta)), requires_grad=False)
        self.tail_amp_w = nn.Parameter(_conv1x3_to_gemm_weight(et.conv_amp.weight.detach() * float(enc_last.act_ang2amp.beta)), requires_grad=False)
        self.tail_amp_b = nn.Parameter(et.conv_amp.bias.detach(), requires_grad=False)
        self.tail_norm = FCStreamNorm(et.norm_ang, et.norm_amp, 101)
        self.tail_a2g_w = nn.Parameter(et.pconv_amp2ang.weight.detach().reshape(16, 48), requires_grad=False)
        self.tail_a2g_b = nn.Parameter(et.pconv_amp2ang.bias.detach(), requires_grad=False)
        self.tail_s_a2g = nn.Parameter(et.act_amp2ang.slope.detach().reshape(16, 101).T.contiguous(), requires_grad=False)
        self.tail_g2a_w = nn.Parameter(et.pconv_ang2amp.weight.detach().reshape(48, 16), requires_grad=False)
        self.tail_g2a_b = nn.Parameter(et.pconv_ang2amp.bias.detach(), requires_grad=False)
        self.tail_s_g2a = nn.Parameter(et.act_ang2amp.slope.detach().reshape(48, 101).T.contiguous(), requires_grad=False)
        self.tail_beta_a2g = float(et.act_amp2ang.beta)
        self.tail_beta_g2a = float(et.act_ang2amp.beta)

        # TSTransformer Blocks
        w_hh, b_hh = [], []
        self.t_cffn_w1, self.t_cffn_w2 = nn.ParameterList(), nn.ParameterList()
        self.f_cffn_w1, self.f_cffn_w2 = nn.ParameterList(), nn.ParameterList()
        for block in net.TSTransformer:
            for transformer in (block.time_transformer, block.freq_transformer):
                transformer.att = PackedAttention(transformer.att)
                transformer.merged1 = SeqNormPair(transformer.cnorm1, transformer.norm1)
                transformer.merged2 = SeqNormPair(transformer.cnorm2, transformer.norm2)
                transformer.merged3 = SeqNormPair(transformer.cnorm3, transformer.norm3)

            g = block.time_transformer.amp_ffn.gru
            w_hh.extend([g.weight_hh_l0.detach().T, g.weight_hh_l1.detach().T])
            b_hh.extend([g.bias_hh_l0.detach(), g.bias_hh_l1.detach()])

            t_ffn = block.time_transformer.ang_ffn
            tw1 = t_ffn.conv1d.fused_conv.weight.detach().permute(0, 2, 1).reshape(256, 128)
            self.t_cffn_w1.append(nn.Parameter(tw1.T.contiguous(), requires_grad=False))
            tw2 = t_ffn.causal_conv_out.fused_conv.weight.detach()
            # Emit [tap3(now, 32), tap2(+1, 32), tap1(+2, 32), tap0(+3, 32)] -> [128, 128]
            tw2_proj = torch.cat([tw2[:, :, 3], tw2[:, :, 2], tw2[:, :, 1], tw2[:, :, 0]], dim=0).T.contiguous()
            self.t_cffn_w2.append(nn.Parameter(tw2_proj, requires_grad=False))

            f_ffn = block.freq_transformer.ang_ffn
            fw1 = f_ffn.conv1d.fused_conv.weight.detach()  # [256, 32, 4]
            self.f_cffn_w1.append(nn.Parameter(fw1.permute(2, 1, 0).reshape(128, 256).contiguous(), requires_grad=False))
            fw2 = _prepare_frequency_ffn(f_ffn).squeeze(2)  # [32, 128, 4]
            self.f_cffn_w2.append(nn.Parameter(fw2.permute(2, 1, 0).reshape(512, 32).contiguous(), requires_grad=False))

        self.register_buffer("t_gru_w_hh", torch.stack(w_hh).contiguous())
        self.register_buffer("t_gru_b_hh", torch.stack(b_hh).unsqueeze(1).contiguous())

        # Decoder DenseBlock
        (
            self.dec_norms, self.dec_ang_w, self.dec_amp_w, self.dec_amp_b,
            self.dec_a2g_w, self.dec_a2g_b, self.dec_s_a2g,
            self.dec_g2a_w, self.dec_g2a_b, self.dec_s_g2a,
        ) = _extract_dense_block_params(net.decoder.dense_block, 101)

        # Decoder Upsample (fold decoder dense_block's last beta=3.0 and interleave sub-pixels into 2D GEMM)
        u = net.decoder.upsample_layer
        dec_last = net.decoder.dense_block.dense_block[-1][1]
        u_ang_w = complex_weights(u.conv_ang.conv.conv_re.weight.detach(), u.conv_ang.conv.conv_im.weight.detach())
        u_ang_w = (u_ang_w * float(dec_last.act_amp2ang.beta)).squeeze(2).reshape(2, 2, 16, 32, 3).permute(1, 0, 2, 4, 3).reshape(64, 96).contiguous()
        self.up_ang_w = nn.Parameter(u_ang_w, requires_grad=False)
        u_amp_w = (u.conv_amp.conv.weight.detach() * float(dec_last.act_ang2amp.beta)).squeeze(2).reshape(2, 48, 48, 3).permute(0, 1, 3, 2).reshape(96, 144).contiguous()
        self.up_amp_w = nn.Parameter(u_amp_w, requires_grad=False)
        self.up_amp_b = nn.Parameter(u.conv_amp.conv.bias.detach().contiguous(), requires_grad=False)
        self.up_norm = FCStreamNorm(u.norm_ang, u.norm_amp, 202)
        self.up_a2g_w = nn.Parameter(u.pconv_amp2ang.weight.detach().reshape(16, 48), requires_grad=False)
        self.up_a2g_b = nn.Parameter(u.pconv_amp2ang.bias.detach(), requires_grad=False)
        self.up_s_a2g = nn.Parameter(u.act_amp2ang.slope.detach().reshape(16, 202).T.contiguous(), requires_grad=False)
        self.up_g2a_w = nn.Parameter(u.pconv_ang2amp.weight.detach().reshape(48, 16), requires_grad=False)
        self.up_g2a_b = nn.Parameter(u.pconv_ang2amp.bias.detach(), requires_grad=False)
        self.up_s_g2a = nn.Parameter(u.act_ang2amp.slope.detach().reshape(48, 202).T.contiguous(), requires_grad=False)

        # Final Output Convs (fold upsample's beta=3.0 into output head weights)
        ac_w = complex_weights(net.decoder.ang_conv.conv_re.weight.detach(), net.decoder.ang_conv.conv_im.weight.detach())
        ac_w = ac_w * float(u.act_amp2ang.beta)
        self.ang_conv_w = nn.Parameter(ac_w.squeeze(2).permute(0, 2, 1).reshape(2, 64).contiguous(), requires_grad=False)
        amp_c = net.decoder.amp_conv_layer[0]
        mc_w = amp_c.weight.detach() * float(u.act_ang2amp.beta)
        self.amp_conv_w = nn.Parameter(mc_w.squeeze(2).permute(0, 2, 1).reshape(1, 96).contiguous(), requires_grad=False)
        self.amp_conv_b = nn.Parameter(amp_c.bias.detach(), requires_grad=False)

    @staticmethod
    def _rms(x, scale, eps):
        return (x / (x.pow(2).mean(dim=-1, keepdim=True) + eps).sqrt()) * scale

    def _dense_block_ring(
        self, cur_ang, cur_amp, histories, norms, ang_ws, amp_ws, amp_bs,
        a2g_ws, a2g_bs, s_a2gs, g2a_ws, g2a_bs, s_g2as,
        power_sums, inv_denom, slot2, slot4, slot8, f_bins,
    ):
        ang_u = pad_unfold3(cur_ang)
        amp_u = pad_unfold3(cur_amp)
        next_histories = []
        powers = []
        slots = (None, slot2, slot4, slot8)
        for i in range(4):
            now_ang, past_ang = F.linear(ang_u, ang_ws[i]).split(32, dim=1)
            now_amp, past_amp = F.linear(amp_u, amp_ws[i], amp_bs[i]).split(48, dim=1)
            h = histories[i]
            if i == 0:
                present = torch.cat((now_ang, now_amp), dim=1) + h
                next_histories.append(torch.cat((past_ang, past_amp), dim=1))
            else:
                # Ring buffer [1, D, F*80]: gather oldest slot (t % D), emit 2D frame [1, F*80].
                h_head = torch.index_select(h.squeeze(0), 0, slots[i]).reshape(f_bins, 80)
                present = torch.cat((now_ang, now_amp), dim=1) + h_head
                next_histories.append(torch.cat((past_ang, past_amp), dim=1).reshape(1, f_bins * 80))
            rn, in_, an, pt = norms[i](present, power_sums[i], inv_denom)
            powers.append(pt)
            amp_act = F.silu(an)
            mag = torch.sqrt(rn * rn + in_ * in_ + 1e-9)
            w_a2g = torch.sigmoid(s_a2gs[i] * F.linear(amp_act, a2g_ws[i], a2g_bs[i]))
            w_g2a = torch.sigmoid(s_g2as[i] * F.linear(mag, g2a_ws[i], g2a_bs[i]))
            cur_ang = torch.cat((w_a2g * rn, w_a2g * in_), dim=1)
            cur_amp = w_g2a * amp_act
            if i < 3:
                ang_u = torch.cat((pad_unfold3(cur_ang), ang_u), dim=1)
                amp_u = torch.cat((pad_unfold3(cur_amp), amp_u), dim=1)
        return cur_ang, cur_amp, next_histories, powers

    def forward(self, amp, phase, *state):
        net = self.net
        enc_caches, dec_caches = state[0:4], state[4:8]
        keys, values = state[8:12], state[12:16]
        counts_vec, hidden = state[16], state[17]
        in_histories, mid_histories = state[18:22], state[22:26]
        norm_power = state[26]

        # ts_attn_count[0] = clamped history count (0..99); ts_attn_count[1] = modulo-8 ring slot (0..7).
        counts, ring_slot = counts_vec.split(1, dim=0)
        slot8 = ring_slot.to(torch.int64)
        slot4 = torch.remainder(slot8, 4)
        slot2 = torch.remainder(slot8, 2)

        inv_denom = torch.reciprocal(counts + self.prior_denom)
        all_sums = torch.matmul(self.ones_1_99, norm_power.squeeze(0)) + self.all_prior_plus_off
        sum_parts = all_sums.split((64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 1), dim=1)
        enc_sums, dec_sums, in_sum = sum_parts[0:6], sum_parts[6:11], sum_parts[11]

        # Input RMS norm
        amp_f = amp.reshape(201, 1)
        in_p_t = torch.matmul(self.mean_vec_201, amp_f * amp_f)
        in_gain = torch.reciprocal(torch.sqrt(torch.clamp((in_sum + in_p_t) * inv_denom + self.input_rms_eps, min=self.min_mean_eps)))
        amp_norm = amp_f * in_gain

        # Encoder Head
        pha_f = phase.reshape(201, 1)
        ang_in = torch.cat((pha_f.cos(), pha_f.sin()), dim=1)
        h_ang = F.linear(ang_in, self.head_ang_w)
        h_amp = F.linear(amp_norm, self.head_amp_w, self.head_amp_b)
        r0, i0, a0, power0 = self.head_norm(torch.cat((h_ang, h_amp), dim=1), enc_sums[0], inv_denom)
        cur_ang = torch.cat((r0, i0), dim=1)
        cur_amp = F.silu(a0)

        # Encoder DenseBlock
        cur_ang, cur_amp, next_enc_caches, enc_powers = self._dense_block_ring(
            cur_ang, cur_amp, enc_caches, self.enc_norms, self.enc_ang_w, self.enc_amp_w, self.enc_amp_b,
            self.enc_a2g_w, self.enc_a2g_b, self.enc_s_a2g, self.enc_g2a_w, self.enc_g2a_b, self.enc_s_g2a,
            enc_sums[1:5], inv_denom, slot2, slot4, slot8, 201,
        )

        # Encoder Tail
        ap = F.pad(cur_ang, (0, 0, 1, 1))
        mp = F.pad(cur_amp, (0, 0, 1, 1))
        t_ang = F.linear(torch.cat((ap[0:201:2], cur_ang[0:201:2], ap[2:203:2]), dim=1), self.tail_ang_w)
        t_amp = F.linear(torch.cat((mp[0:201:2], cur_amp[0:201:2], mp[2:203:2]), dim=1), self.tail_amp_w, self.tail_amp_b)
        rt, it, at, power5 = self.tail_norm(torch.cat((t_ang, t_amp), dim=1), enc_sums[5], inv_denom)
        amp_act = F.silu(at)
        mag = torch.sqrt(rt * rt + it * it + 1e-9)
        w_a2g = self.tail_beta_a2g * torch.sigmoid(self.tail_s_a2g * F.linear(amp_act, self.tail_a2g_w, self.tail_a2g_b))
        w_g2a = self.tail_beta_g2a * torch.sigmoid(self.tail_s_g2a * F.linear(mag, self.tail_g2a_w, self.tail_g2a_b))
        x_ang = torch.cat((w_a2g * rt, w_a2g * it), dim=1)
        x_amp = w_g2a * amp_act

        # Shared 2D [1, 100] causal attention bias
        past = keys[0].size(1)
        invalid = torch.arange(past, dtype=counts.dtype) >= counts
        bias = invalid.to(counts.dtype) * torch.finfo(counts.dtype).min
        mask_bias = F.pad(bias, (0, 1)).reshape(1, past + 1)

        # Batched Time-GRU recurrent projections across all 4 blocks * 2 layers
        hh_all = torch.matmul(hidden, self.t_gru_w_hh) + self.t_gru_b_hh
        rg_all, rc_all = hh_all.split((192, 96), dim=-1)
        h_prevs = hidden.reshape(808, 96).split(101, dim=0)
        rgs = rg_all.reshape(808, 192).split(101, dim=0)
        rcs = rc_all.reshape(808, 96).split(101, dim=0)

        next_keys, next_values, next_hidden = [], [], []
        next_in, next_mid = [], []

        for i, block in enumerate(net.TSTransformer):
            # --- Time Transformer ---
            tb = block.time_transformer
            m1, m2, m3 = tb.merged1, tb.merged2, tb.merged3
            att = tb.att

            ang_n1 = self._rms(x_ang, m1.angle_scale, m1.angle_eps)
            amp_n1 = self._rms(x_amp, m1.amp_scale, m1.amp_eps)
            qkv = F.linear(torch.cat((ang_n1, amp_n1), dim=-1), att.qkv)
            q, k, v = qkv.split(96, dim=-1)
            q_r = q.reshape(404, 24, 1)
            k_r = k.reshape(404, 1, 24)
            v_r = v.reshape(404, 1, 24)
            scores = torch.cat((keys[i] @ q_r, k_r @ q_r), dim=1).reshape(404, past + 1)
            weights = (scores + mask_bias).softmax(dim=-1).reshape(404, 1, past + 1)
            w_past, w_now = weights.split((past, 1), dim=-1)
            attended = w_past @ values[i] + w_now * v_r
            att_out = F.linear(attended.reshape(101, 96), att.out, att.out_bias)
            att_ang, att_amp = att_out.split((32, 48), dim=-1)
            next_keys.append(k_r.squeeze(1))
            next_values.append(v_r.squeeze(1))

            h_ang = x_ang + att_ang
            h_amp = x_amp + att_amp
            ang_n2 = self._rms(h_ang, m2.angle_scale, m2.angle_eps)
            amp_n2 = self._rms(h_amp, m2.amp_scale, m2.amp_eps)

            g = tb.amp_ffn.gru
            gx = amp_n2
            for layer_idx in range(2):
                idx_h = 2 * i + layer_idx
                prev = h_prevs[idx_h]
                inp = F.linear(gx, getattr(g, f"weight_ih_l{layer_idx}"), getattr(g, f"bias_ih_l{layer_idx}"))
                ig, ic = inp.split((192, 96), dim=-1)
                r_gate, z_gate = (ig + rgs[idx_h]).sigmoid().split(96, dim=-1)
                cand = (ic + r_gate * rcs[idx_h]).tanh()
                gx = cand + z_gate * (prev - cand)
                next_hidden.append(gx)
            ffn_amp = tb.amp_ffn.linear(F.leaky_relu(gx))

            win = torch.cat((in_histories[i], ang_n2), dim=1)
            proj = torch.matmul(win, self.t_cffn_w1[i])
            c_r, c_gr, c_i, c_gi = proj.split(64, dim=-1)
            c_mag = torch.sqrt(c_gr * c_gr + c_gi * c_gi + 1e-9)
            c_gate = F.silu(tb.ang_ffn.gate_ln(c_mag))
            c_cur = torch.cat((c_r * c_gate, c_i * c_gate), dim=-1)
            p_now, p12, p3 = torch.matmul(c_cur, self.t_cffn_w2[i]).split((32, 64, 32), dim=-1)
            m0, m12 = mid_histories[i].split((32, 64), dim=-1)
            ffn_ang = p_now + m0
            next_in.append(win[:, 32:])
            next_mid.append(torch.cat((m12 + p12, p3), dim=-1))

            y_ang = self._rms(h_ang + ffn_ang, m3.angle_scale, m3.angle_eps)
            y_amp = self._rms(h_amp + ffn_amp, m3.amp_scale, m3.amp_eps)
            x_ang = x_ang + y_ang
            x_amp = x_amp + y_amp

            # --- Frequency Transformer ---
            fb = block.freq_transformer
            fm1, fm2, fm3 = fb.merged1, fb.merged2, fb.merged3
            fatt = fb.att

            ang_n1 = self._rms(x_ang, fm1.angle_scale, fm1.angle_eps)
            amp_n1 = self._rms(x_amp, fm1.amp_scale, fm1.amp_eps)
            fqkv = F.linear(torch.cat((ang_n1, amp_n1), dim=-1).unsqueeze(0), fatt.qkv)
            fq, fk, fv = fqkv.split(96, dim=-1)
            fqh = fq.reshape(1, 101, 4, 24).transpose(1, 2)
            fkh = fk.reshape(1, 101, 4, 24).transpose(1, 2)
            fvh = fv.reshape(1, 101, 4, 24).transpose(1, 2)
            fatt_out = ((fqh @ fkh.transpose(-1, -2)).softmax(dim=-1) @ fvh).transpose(1, 2).reshape(101, 96)
            fatt_proj = F.linear(fatt_out, fatt.out, fatt.out_bias)
            fatt_ang, fatt_amp = fatt_proj.split((32, 48), dim=-1)

            h_ang = x_ang + fatt_ang
            h_amp = x_amp + fatt_amp
            ang_n2 = self._rms(h_ang, fm2.angle_scale, fm2.angle_eps)
            amp_n2 = self._rms(h_amp, fm2.amp_scale, fm2.amp_eps)

            f_gru_out, _ = fb.amp_ffn.gru(amp_n2.unsqueeze(0))
            ffn_amp = fb.amp_ffn.linear(F.leaky_relu(f_gru_out.squeeze(0)))

            fp = F.pad(ang_n2, (0, 0, 3, 3))
            fw1_in = torch.cat((fp[0:104], fp[1:105], fp[2:106], fp[3:107]), dim=1)
            fy = torch.matmul(fw1_in, self.f_cffn_w1[i])
            fr, fgr, fi, fgi = fy.split(64, dim=1)
            f_mag = torch.sqrt(fgr * fgr + fgi * fgi + 1e-9)
            f_gate = F.silu(fb.ang_ffn.gate_ln(f_mag))
            f_gated = torch.cat((fr * f_gate, fi * f_gate), dim=1)
            fw2_in = torch.cat((f_gated[0:101], f_gated[1:102], f_gated[2:103], f_gated[3:104]), dim=1)
            ffn_ang = torch.matmul(fw2_in, self.f_cffn_w2[i])

            y_ang = self._rms(h_ang + ffn_ang, fm3.angle_scale, fm3.angle_eps)
            y_amp = self._rms(h_amp + ffn_amp, fm3.amp_scale, fm3.amp_eps)
            x_ang = x_ang + y_ang
            x_amp = x_amp + y_amp

        # Decoder DenseBlock
        cur_ang, cur_amp, next_dec_caches, dec_powers = self._dense_block_ring(
            x_ang, x_amp, dec_caches, self.dec_norms, self.dec_ang_w, self.dec_amp_w, self.dec_amp_b,
            self.dec_a2g_w, self.dec_a2g_b, self.dec_s_a2g, self.dec_g2a_w, self.dec_g2a_b, self.dec_s_g2a,
            dec_sums[0:4], inv_denom, slot2, slot4, slot8, 101,
        )

        # Decoder Upsample
        u_ang = F.linear(pad_unfold3(cur_ang), self.up_ang_w).reshape(202, 32)
        u_amp = F.linear(pad_unfold3(cur_amp), self.up_amp_w, self.up_amp_b).reshape(202, 48)
        ru, iu, au, power4 = self.up_norm(torch.cat((u_ang, u_amp), dim=1), dec_sums[4], inv_denom)
        amp_act = F.silu(au)
        mag = torch.sqrt(ru * ru + iu * iu + 1e-9)
        w_a2g = torch.sigmoid(self.up_s_a2g * F.linear(amp_act, self.up_a2g_w, self.up_a2g_b))
        w_g2a = torch.sigmoid(self.up_s_g2a * F.linear(mag, self.up_g2a_w, self.up_g2a_b))
        ang_up = torch.cat((w_a2g * ru, w_a2g * iu), dim=1)
        amp_up = w_g2a * amp_act

        norm_power_frame = torch.cat((power0, *enc_powers, power5, *dec_powers, power4, in_p_t), dim=1) + self.all_power_add

        # Output Heads
        ri = F.linear(torch.cat((ang_up[0:201], ang_up[1:202]), dim=1), self.ang_conv_w) + 1e-9
        real_f, imag_f = ri.split(1, dim=1)
        phase_out = phase_angle(imag_f, real_f).unsqueeze(0)
        amp_out = F.relu(F.linear(torch.cat((amp_up[0:201], amp_up[1:202]), dim=1), self.amp_conv_w, self.amp_conv_b)).unsqueeze(0) / in_gain.unsqueeze(0)
        inv_r = torch.reciprocal(torch.sqrt(real_f * real_f + imag_f * imag_f)).unsqueeze(0)
        spectrum = torch.stack((amp_out * (real_f.unsqueeze(0) * inv_r), amp_out * (imag_f.unsqueeze(0) * inv_r)), dim=-1)

        next_count_val = (counts + 1.0).clamp(max=float(past))
        next_slot = torch.where(ring_slot >= 7.0, torch.zeros_like(ring_slot), ring_slot + 1.0)
        next_count = torch.cat((next_count_val, next_slot), dim=0)
        next_hidden_t = torch.cat(next_hidden, dim=0).reshape(8, 101, 96)

        return (
            amp_out, phase_out, spectrum,
            *next_enc_caches, *next_dec_caches,
            *next_keys, *next_values,
            next_count, next_hidden_t,
            *next_in, *next_mid,
            norm_power_frame,
        )


def lower_square_ops(graph):
    """Replace Pow(x, 2) with Mul(x, x) except when feeding ReduceMean (RMSNorm pattern)."""
    inits = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    consts = {}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    consts[node.output[0]] = numpy_helper.to_array(attr.t)
    consumers = defaultdict(list)
    for node in graph.node:
        for inp in node.input:
            consumers[inp].append(node)
    for node in graph.node:
        if node.op_type == "Pow" and not node.domain:
            arr = inits.get(node.input[1], consts.get(node.input[1]))
            if arr is not None and arr.size == 1 and float(arr.reshape(-1)[0]) == 2.0:
                if any(c.op_type == "ReduceMean" for c in consumers[node.output[0]]):
                    continue
                node.op_type = "Mul"
                node.input[1] = node.input[0]


def build_cache():
    return [
        # enc_cache_1..4: 2D direct state for D=1; external rings [1, D, 201*80] for D=2,4,8
        torch.zeros(201, 80),
        torch.zeros(1, 2, 201 * 80),
        torch.zeros(1, 4, 201 * 80),
        torch.zeros(1, 8, 201 * 80),
        # dec_cache_1..4: 2D direct state for D=1; external rings [1, D, 101*80] for D=2,4,8
        torch.zeros(101, 80),
        torch.zeros(1, 2, 101 * 80),
        torch.zeros(1, 4, 101 * 80),
        torch.zeros(1, 8, 101 * 80),
        # ts_k_cache_1..4, ts_v_cache_1..4: external rings [404, 99, 24]
        *(torch.zeros(404, 99, 24) for _ in range(8)),
        # ts_attn_count [2] ([clamped_count, mod8_slot]), ts_gru_cache [8, 101, 96]
        torch.zeros(2),
        torch.zeros(8, 101, 96),
        # ts_ang_in_history_1..4, ts_ang_mid_history_1..4: flat 2D [101, 96]
        *(torch.zeros(101, 96) for _ in range(4)),
        *(torch.zeros(101, 96) for _ in range(4)),
        # unified norm_power_cache: external ring [1, 99, 705]
        torch.zeros(1, 99, 705),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="GRE-Net-Streaming checkout")
    parser.add_argument("--output", type=Path, default=Path(MODEL_FILENAME), help="Output path (defaults to stream.onnx)")
    args = parser.parse_args()
    output = args.output
    stream = load_stream(args.source)

    names_in = ["noisy_amp_t", "noisy_pha_t", *CACHE_NAMES]
    names_out = ["denoised_amp_t", "denoised_pha_t", "denoised_com_t", *(f"{name}_out" for name in CACHE_NAMES)]
    for idx in RING_CACHE_INDICES:
        names_out[3 + idx] = f"{CACHE_NAMES[idx]}_frame"

    torch.set_num_threads(1)
    torch.manual_seed(0)
    cache = build_cache()
    wrapper = StaticStream(stream).eval()
    with TemporaryDirectory() as temp:
        raw = Path(temp) / MODEL_FILENAME
        with torch.no_grad():
            torch.onnx.export(
                wrapper, (torch.rand(1, 201, 1), torch.randn(1, 201, 1), *cache), raw,
                input_names=names_in, output_names=names_out, opset_version=17, dynamo=False,
            )
        exported = onnx.load(raw)

    lower_square_ops(exported.graph)
    simplified, valid = simplify(exported)
    if not valid:
        raise RuntimeError("ONNX simplification failed")
    attn_count, fused = fuse_frequency_attention(simplified)
    if attn_count != 4:
        raise RuntimeError(f"Expected four frequency attention subgraphs, matched {attn_count}")
    skip_count, fused = fuse_skip_rms_norm(fused)
    if skip_count != 46:
        raise RuntimeError(f"Expected 46 SkipSimplifiedLayerNormalization fusions, matched {skip_count}")
    gru_count, fused = strip_batch1_gru_transposes(fused)
    if gru_count != 4:
        raise RuntimeError(f"Expected four batch-1 GRU transpose strips, matched {gru_count}")

    used = {name for node in fused.graph.node for name in node.input}
    used.update(value.name for value in (*fused.graph.input, *fused.graph.output))
    inits = [tensor for tensor in fused.graph.initializer if tensor.name in used]
    fused.graph.ClearField("initializer")
    fused.graph.initializer.extend(inits)
    fused.graph.ClearField("value_info")
    onnx.checker.check_model(fused)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(fused, output)
    print(f"Exported {output} ({len(fused.graph.node)} nodes, {attn_count} MHA, {skip_count} SkipRMSNorm, {gru_count} GRU)")


if __name__ == "__main__":
    main()
