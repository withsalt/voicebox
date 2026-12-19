from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MicNormMode = Literal["none", "freq_cmvn", "freq_ema_cmn"]
SpeakerArch = Literal["arch_a", "arch_b", "arch_c", "arch_d", "arch_e", "arch_e_dual", "arch_f", "probe_linear"]


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (torch.pow(10.0, mel / 2595.0) - 1.0)


def _kaldi_mel_scale(freq: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float32) / 700.0)


@dataclass(frozen=True)
class SpeakerDtdConfig:
    sample_rate: int = 16000
    frame_length: int = 640
    hop_length: int = 320
    frequency_bands: int = 80
    projection_size: int = 288
    hidden_size: int = 288
    gru_layers: int = 3
    dropout: float = 0.1
    speaker_embedding_dim: int = 256
    mic_norm_mode: MicNormMode = "freq_ema_cmn"
    speaker_arch: SpeakerArch = "arch_d"
    film_bottleneck: int = 64
    speaker_dropout: float = 0.15
    ema_cmn_alpha: float = 0.02
    causal_pool_alpha: float = 0.08
    cos_init_scale: float = 12.0
    cos_init_bias: float = -3.5

    @property
    def speaker_hidden_size(self) -> int:
        if self.speaker_arch == "arch_b":
            return 192
        return 256

    @property
    def uses_dual_tap(self) -> bool:
        return self.speaker_arch == "arch_e_dual"

    @property
    def speaker_gru_layers(self) -> int:
        if self.speaker_arch in ("arch_a", "arch_d", "arch_e", "arch_e_dual", "arch_f"):
            return 2
        if self.speaker_arch in ("arch_b", "arch_c"):
            return 1
        return 0

    @property
    def speaker_state_layers(self) -> int:
        if self.speaker_arch == "arch_f":
            # 0-1: 256x2 GRU, 2-3: CausalTSTP (s1, s2), 4-5: (z_fast, z_med), 6-50: 45 rows (11,520 floats) 2D conv ring bufs
            return 51
        if self.speaker_arch in ("arch_e", "arch_e_dual"):
            # layers 0-1 = 256x2 encoder GRU, layer 2 = fast causal z_pool (a=0.18), layer 3 = med causal z_pool (a=0.06)
            return 4
        if self.speaker_arch in ("arch_a", "arch_c", "arch_d"):
            return 2
        if self.speaker_arch == "arch_b":
            return 1
        return 1

    @property
    def uses_cmn_state(self) -> bool:
        return self.mic_norm_mode == "freq_ema_cmn"

    @property
    def cmn_state_dim(self) -> int:
        if self.speaker_arch == "arch_f" and self.mic_norm_mode == "freq_ema_cmn":
            # [cmn_num (80), cmn_den (1), tstp_sw (1)]
            return self.frequency_bands + 2
        if self.speaker_arch == "arch_e_dual" and self.mic_norm_mode == "freq_ema_cmn":
            # [post_num (80), post_den (1), mic_num (80), mic_den (1)] = 162 for dual-tap speech-only causal CMN
            return (self.frequency_bands + 1) * 2
        if self.speaker_arch == "arch_e" and self.mic_norm_mode == "freq_ema_cmn":
            # [num (80), den (1)] for p_near-gated speech-only causal CMN
            return self.frequency_bands + 1
        return self.frequency_bands

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class SpeakerDtdComplexity:
    total_parameters: int
    trainable_parameters: int
    frozen_parameters: int
    frontend_macs_per_second: int
    general_neural_macs_per_second: int
    speaker_neural_macs_per_second: int
    total_macs_per_second: int


@dataclass
class SpeakerDtdOutput:
    logit_near: torch.Tensor
    p_near: torch.Tensor
    logit_spk: torch.Tensor
    p_spk: torch.Tensor
    p_target: torch.Tensor
    z_emb: torch.Tensor
    cos_sim: torch.Tensor
    state_near: torch.Tensor
    state_spk: torch.Tensor
    state_cmn: torch.Tensor | None = None
    clean_mel_hat: torch.Tensor | None = None


class FixedComplexFilterbank(nn.Module):
    """Exact copy of candidate-01 deterministic complex filterbank, also exposing raw mic_log_power."""

    def __init__(self, config: SpeakerDtdConfig):
        super().__init__()
        self.frame_length = config.frame_length
        self.hop_length = config.hop_length
        self.frequency_bands = config.frequency_bands

        low_mel = _hz_to_mel(torch.tensor(60.0))
        high_mel = _hz_to_mel(torch.tensor(config.sample_rate / 2.0 - 100.0))
        center_hz = _mel_to_hz(torch.linspace(low_mel, high_mel, config.frequency_bands))
        sample_index = torch.arange(config.frame_length, dtype=torch.float32)
        phase = 2.0 * torch.pi * center_hz[:, None] * sample_index[None, :] / config.sample_rate
        window = torch.hann_window(config.frame_length, periodic=False)
        real = torch.cos(phase) * window
        imag = -torch.sin(phase) * window
        real = real / real.square().sum(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        imag = imag / imag.square().sum(dim=1, keepdim=True).sqrt().clamp_min(1e-8)
        self.register_buffer("filters", torch.cat((real, imag), dim=0).unsqueeze(1), persistent=True)

    def _complex_spectrum(self, waveform: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.backends.cudnn.flags(enabled=not waveform.is_cuda):
            spectrum = F.conv1d(waveform.unsqueeze(1), self.filters, stride=self.hop_length)
        return spectrum.split(self.frequency_bands, dim=1)

    def forward(self, microphone: torch.Tensor, render: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mic_real, mic_imag = self._complex_spectrum(microphone)
        render_real, render_imag = self._complex_spectrum(render)

        epsilon = 1e-6
        mic_power = mic_real.square() + mic_imag.square()
        render_power = render_real.square() + render_imag.square()
        mic_log_power = torch.log(mic_power + epsilon)
        render_log_power = torch.log(render_power + epsilon)
        log_ratio = (mic_log_power - render_log_power).clamp(-12.0, 12.0)

        normalizer = torch.sqrt((mic_power + epsilon) * (render_power + epsilon))
        phase_cosine = (mic_real * render_real + mic_imag * render_imag) / normalizer
        phase_sine = (mic_imag * render_real - mic_real * render_imag) / normalizer

        features = torch.cat(
            (
                mic_log_power.clamp(-14.0, 6.0) / 7.0,
                render_log_power.clamp(-14.0, 6.0) / 7.0,
                log_ratio / 6.0,
                phase_cosine,
                phase_sine,
            ),
            dim=1,
        )
        return features.transpose(1, 2), mic_log_power.transpose(1, 2)


class FrozenKaldiMelFilterbank(nn.Module):
    """Frozen 512-pt (32ms) Hamming DFT + 80-bin triangular Kaldi Mel filterbank (preemph=0.97) on latest 512 mic samples.

    Zero trainable parameters, pure Conv1d + MatMul + Log (standard opset 17 ONNX).
    Covers every harmonic from 20 Hz to 8000 Hz without inter-band gaps, aligned identically to the 399 DTD hops.
    """

    def __init__(self, sample_rate: int = 16000, fft_size: int = 512, hop_length: int = 320, num_bins: int = 80):
        super().__init__()
        self.fft_size = fft_size
        self.hop_length = hop_length
        self.num_bins = num_bins
        self.offset = 640 - fft_size  # 128 samples -> takes latest 32 ms of each 40 ms DTD window

        n = np.arange(fft_size, dtype=np.float64)
        k = np.arange(fft_size // 2, dtype=np.float64)
        hamming = 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (fft_size - 1))
        angle = 2.0 * np.pi * k[:, None] * n[None, :] / float(fft_size)
        real = (np.cos(angle) * hamming[None, :]).astype(np.float32)
        imag = (-np.sin(angle) * hamming[None, :]).astype(np.float32)
        dft_filters = torch.from_numpy(np.concatenate([real, imag], axis=0)[:, None, :])  # [512, 1, 512]
        self.register_buffer("dft_filters", dft_filters, persistent=True)

        # Exact Kaldi triangular Mel matrix [256, 80] (20 Hz .. Nyquist)
        num_fft_bins = fft_size // 2
        fft_bin_width = np.float32(sample_rate) / np.float32(fft_size)
        mel_low = np.float32(_kaldi_mel_scale(20.0))
        mel_high = np.float32(_kaldi_mel_scale(sample_rate / 2.0))
        mel_delta = (mel_high - mel_low) / np.float32(num_bins + 1)
        freqs = np.arange(num_fft_bins, dtype=np.float32) * fft_bin_width
        mels = np.asarray(_kaldi_mel_scale(freqs), dtype=np.float32)
        mel_mat = np.zeros((num_fft_bins, num_bins), dtype=np.float32)
        for b in range(num_bins):
            left = mel_low + np.float32(b) * mel_delta
            center = mel_low + np.float32(b + 1) * mel_delta
            right = mel_low + np.float32(b + 2) * mel_delta
            up = (mels - left) / (center - left)
            down = (right - mels) / (right - center)
            mel_mat[:, b] = np.where((mels > left) & (mels < right), np.where(mels <= center, up, down), 0.0)
        self.register_buffer("mel_matrix", torch.from_numpy(mel_mat), persistent=True)

    def forward(self, microphone: torch.Tensor) -> torch.Tensor:
        # Preemphasis 0.97 on [offset:] aligned to latest 512 samples of each 640-sample frame
        pre = microphone[:, self.offset :] - 0.97 * microphone[:, self.offset - 1 : -1]
        if microphone.is_cuda:
            # Fast cuBLAS GEMM path on GPU (~2.5x faster than non-cuDNN conv1d)
            frames = pre.unfold(1, self.fft_size, self.hop_length)  # [B, T, 512]
            spec = torch.matmul(frames, self.dft_filters.squeeze(1).t())  # [B, T, 512]
            re, im = spec.split(self.fft_size // 2, dim=-1)
            power = re.square() + im.square()  # [B, T, 256]
        else:
            spec = F.conv1d(pre.unsqueeze(1), self.dft_filters, stride=self.hop_length)
            re, im = spec.split(self.fft_size // 2, dim=1)
            power = (re.square() + im.square()).transpose(1, 2)  # [B, T, 256]
        mel_energy = torch.matmul(power, self.mel_matrix)  # [B, T, 80]
        return torch.log(mel_energy.clamp_min(1e-6))


class FrozenKaldiMel10ms(nn.Module):
    """Exact WeSpeaker-matched 25ms (400-sample) Hamming window, 10ms (160-sample) hop, 512-pt DFT + 80-bin Kaldi Mel.

    Extracts EXACTLY 2 causal 10ms sub-frames per 640-sample (20ms-hop) DTD frame ([80:480] and [240:640]),
    with zero future lookahead and exact continuity across consecutive 320-sample DTD hops.
    """

    def __init__(self, sample_rate: int = 16000, frame_length: int = 400, hop_length: int = 160, fft_size: int = 512, num_bins: int = 80):
        super().__init__()
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.fft_size = fft_size
        self.num_bins = num_bins
        self.offset = 80  # 640 - 400 - 160 = 80 -> yields [80:480] and [240:640] on 640-sample hop!

        n = np.arange(frame_length, dtype=np.float64)
        k = np.arange(fft_size // 2, dtype=np.float64)
        hamming = 0.54 - 0.46 * np.cos(2.0 * np.pi * n / (frame_length - 1))
        angle = 2.0 * np.pi * k[:, None] * n[None, :] / float(fft_size)
        real = (np.cos(angle) * hamming[None, :]).astype(np.float32)
        imag = (-np.sin(angle) * hamming[None, :]).astype(np.float32)
        dft_filters = torch.from_numpy(np.concatenate([real, imag], axis=0)[:, None, :])  # [512, 1, 400]
        self.register_buffer("dft_filters", dft_filters, persistent=True)

        num_fft_bins = fft_size // 2
        fft_bin_width = np.float32(sample_rate) / np.float32(fft_size)
        mel_low = np.float32(_kaldi_mel_scale(20.0))
        mel_high = np.float32(_kaldi_mel_scale(sample_rate / 2.0))
        mel_delta = (mel_high - mel_low) / np.float32(num_bins + 1)
        freqs = np.arange(num_fft_bins, dtype=np.float32) * fft_bin_width
        mels = np.asarray(_kaldi_mel_scale(freqs), dtype=np.float32)
        mel_mat = np.zeros((num_fft_bins, num_bins), dtype=np.float32)
        for b in range(num_bins):
            left = mel_low + np.float32(b) * mel_delta
            center = mel_low + np.float32(b + 1) * mel_delta
            right = mel_low + np.float32(b + 2) * mel_delta
            up = (mels - left) / (center - left)
            down = (right - mels) / (right - center)
            mel_mat[:, b] = np.where((mels > left) & (mels < right), np.where(mels <= center, up, down), 0.0)
        self.register_buffer("mel_matrix", torch.from_numpy(mel_mat), persistent=True)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        pre = waveform[:, self.offset :] - 0.97 * waveform[:, self.offset - 1 : -1]
        if waveform.is_cuda:
            frames = pre.unfold(1, self.frame_length, self.hop_length)  # [B, 2T, 400]
            spec = torch.matmul(frames, self.dft_filters.squeeze(1).t())  # [B, 2T, 512]
            re, im = spec.split(self.fft_size // 2, dim=-1)
            power = re.square() + im.square()
        else:
            spec = F.conv1d(pre.unsqueeze(1), self.dft_filters, stride=self.hop_length)
            re, im = spec.split(self.fft_size // 2, dim=1)
            power = (re.square() + im.square()).transpose(1, 2)
        mel_energy = torch.matmul(power, self.mel_matrix)  # [B, 2T, 80]
        return torch.log(mel_energy.clamp_min(1e-6))


def _fast_causal_conv2d(
    x: torch.Tensor,
    buf: torch.Tensor,
    conv: nn.Conv2d,
    buf_t: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-equivalent streaming Causal Conv2d (cuBLAS unfold+linear on CUDA, standard Conv2d on CPU/ONNX)."""
    x_cat = torch.cat((buf, x), dim=2)
    next_buf = x_cat[:, :, -buf_t:, :]
    if not x.is_cuda:
        return conv(x_cat), next_buf
    k_t, k_f = conv.kernel_size
    s_t, s_f = conv.stride
    _, pad_f = conv.padding
    xp = F.pad(x_cat, (pad_f, pad_f, 0, 0)) if pad_f > 0 else x_cat
    patches = xp.unfold(2, k_t, s_t).unfold(3, k_f, s_f)
    bsz, c_in, t_out, f_out, _, _ = patches.shape
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(bsz * t_out * f_out, c_in * k_t * k_f)
    w = conv.weight.reshape(conv.out_channels, c_in * k_t * k_f)
    y = F.linear(patches, w, conv.bias).view(bsz, t_out, f_out, conv.out_channels).permute(0, 3, 1, 2).contiguous()
    return y, next_buf


def _gn2d_causal_frame(x: torch.Tensor, gn: nn.GroupNorm) -> torch.Tensor:
    """Apply GroupNorm strictly per time step [B*T, C, F] so streaming T=1 and sequence T>1 are bit-exact."""
    bsz, ch, steps, freq = x.shape
    y = gn(x.permute(0, 2, 1, 3).reshape(bsz * steps, ch, freq))
    return y.view(bsz, steps, ch, freq).permute(0, 2, 1, 3)


class CausalResNet2DStem(nn.Module):
    """8-layer streaming Causal 2D Time-Frequency ResNet Stem (10ms -> 20ms, zero future lookahead)."""

    RING_FLOATS = 11520  # 45 * 256 exact!

    def __init__(self, in_channels: int = 4, out_dim: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=(3, 5), stride=(1, 2), padding=(0, 2))  # 10ms, F 80->40
        self.gn1 = nn.GroupNorm(4, 32)
        self.conv2 = nn.Conv2d(32, 48, kernel_size=(3, 3), stride=(2, 2), padding=(0, 1))  # 10ms->20ms, F 40->20
        self.gn2 = nn.GroupNorm(8, 48)
        self.res1a = nn.Conv2d(48, 48, kernel_size=(3, 3), stride=(1, 1), padding=(0, 1))  # 20ms, F=20
        self.gn1a = nn.GroupNorm(8, 48)
        self.res1b = nn.Conv2d(48, 48, kernel_size=(3, 3), stride=(1, 1), padding=(0, 1))
        self.gn1b = nn.GroupNorm(8, 48)
        self.conv3 = nn.Conv2d(48, 64, kernel_size=(3, 3), stride=(1, 2), padding=(0, 1))  # 20ms, F 20->10
        self.gn3 = nn.GroupNorm(8, 64)
        self.res2a = nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(0, 1))  # 20ms, F=10
        self.gn2a = nn.GroupNorm(8, 64)
        self.res2b = nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(0, 1))
        self.gn2b = nn.GroupNorm(8, 64)
        self.conv4 = nn.Conv2d(64, 96, kernel_size=(3, 3), stride=(1, 2), padding=(0, 1))  # 20ms, F 10->5
        self.gn4 = nn.GroupNorm(8, 96)
        self.proj = nn.Sequential(
            nn.Linear(96 * 5, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor, ring_flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = x.shape[0]
        specs = (
            (self.in_channels, 2, 80),
            (32, 1, 40),
            (48, 2, 20),
            (48, 2, 20),
            (48, 2, 20),
            (64, 2, 10),
            (64, 2, 10),
            (64, 2, 10),
        )
        sizes = [c * t * f for c, t, f in specs]
        chunks = torch.split(ring_flat, sizes, dim=1)
        b1, b2, b3, b4, b5, b6, b7, b8 = [ck.view(bsz, c, t, f) for ck, (c, t, f) in zip(chunks, specs)]

        h, nb1 = _fast_causal_conv2d(x, b1, self.conv1, 2)
        h = F.silu(_gn2d_causal_frame(h, self.gn1))

        h, nb2 = _fast_causal_conv2d(h, b2, self.conv2, 1)
        h = F.silu(_gn2d_causal_frame(h, self.gn2))

        r, nb3 = _fast_causal_conv2d(h, b3, self.res1a, 2)
        r = F.silu(_gn2d_causal_frame(r, self.gn1a))
        r, nb4 = _fast_causal_conv2d(r, b4, self.res1b, 2)
        h = F.silu(h + _gn2d_causal_frame(r, self.gn1b))

        h, nb5 = _fast_causal_conv2d(h, b5, self.conv3, 2)
        h = F.silu(_gn2d_causal_frame(h, self.gn3))

        r, nb6 = _fast_causal_conv2d(h, b6, self.res2a, 2)
        r = F.silu(_gn2d_causal_frame(r, self.gn2a))
        r, nb7 = _fast_causal_conv2d(r, b7, self.res2b, 2)
        h = F.silu(h + _gn2d_causal_frame(r, self.gn2b))

        h, nb8 = _fast_causal_conv2d(h, b8, self.conv4, 2)
        h = F.silu(_gn2d_causal_frame(h, self.gn4))

        next_ring = torch.cat([nb.reshape(bsz, -1) for nb in (nb1, nb2, nb3, nb4, nb5, nb6, nb7, nb8)], dim=1)
        out_seq = h.permute(0, 2, 1, 3).reshape(bsz, h.shape[2], 96 * 5)
        return self.proj(out_seq), next_ring


def _fast_conv1d(
    x: torch.Tensor,
    conv: nn.Conv1d,
) -> torch.Tensor:
    """Bit-equivalent Conv1d: cuBLAS unfold+linear on CUDA (avoids 1500x slow non-cuDNN fallback), standard F.conv1d on CPU/ONNX."""
    if not x.is_cuda:
        return conv(x)
    # x: [N, C_in, L]
    pad = conv.padding[0]
    stride = conv.stride[0]
    k = conv.kernel_size[0]
    xp = F.pad(x, (pad, pad)) if pad > 0 else x
    # patches: [N, C_in, L_out, K] -> [N, L_out, C_in * K]
    patches = xp.unfold(2, k, stride).permute(0, 2, 1, 3).reshape(x.shape[0], -1, conv.in_channels * k)
    w = conv.weight.reshape(conv.out_channels, conv.in_channels * k)
    y = F.linear(patches, w, conv.bias)  # [N, L_out, C_out]
    return y.transpose(1, 2).contiguous()


class FreqConvStem(nn.Module):
    """Per-frame 1D frequency-axis convolutional stem (100% causal, zero time lookahead, GroupNorm for batch=1 parity)."""

    def __init__(self, in_channels: int, out_dim: int = 192, *, rich: bool = False):
        super().__init__()
        self.rich = rich
        if rich:
            self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=5, stride=2, padding=2)  # 80 -> 40
            self.gn1 = nn.GroupNorm(4, 32)
            self.conv2 = nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1)  # 40 -> 20
            self.gn2 = nn.GroupNorm(8, 64)
            self.conv_res = nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=1)
            self.gn_res = nn.GroupNorm(8, 64)
            self.conv_res2 = nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=1)
            self.gn_res2 = nn.GroupNorm(8, 64)
            self.conv3 = nn.Conv1d(64, 96, kernel_size=3, stride=2, padding=1)  # 20 -> 10
            self.gn3 = nn.GroupNorm(8, 96)
            self.proj = nn.Sequential(
                nn.Linear(96 * 10, out_dim),
                nn.LayerNorm(out_dim),
                nn.SiLU(),
            )
            self.flat_dim = 960
        else:
            self.conv1 = nn.Conv1d(in_channels, 32, kernel_size=5, stride=2, padding=2)  # 80 -> 40
            self.gn1 = nn.GroupNorm(4, 32)
            self.conv2 = nn.Conv1d(32, 48, kernel_size=3, stride=2, padding=1)  # 40 -> 20
            self.gn2 = nn.GroupNorm(4, 48)
            self.conv_res = nn.Conv1d(48, 48, kernel_size=3, stride=1, padding=1)  # full 48->48 k=3 (cuBLAS GEMM!)
            self.gn_res = nn.GroupNorm(4, 48)
            self.conv_res2 = None
            self.gn_res2 = None
            self.conv3 = nn.Conv1d(48, 64, kernel_size=3, stride=2, padding=1)  # 20 -> 10
            self.gn3 = nn.GroupNorm(8, 64)
            self.proj = nn.Sequential(
                nn.Linear(64 * 10, out_dim),
                nn.LayerNorm(out_dim),
                nn.SiLU(),
            )
            self.flat_dim = 640

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, 80] -> [B*T, C, 80]
        bsz, steps, ch, freq = x.shape
        h = x.reshape(bsz * steps, ch, freq)
        h = F.silu(self.gn1(_fast_conv1d(h, self.conv1)))
        h = F.silu(self.gn2(_fast_conv1d(h, self.conv2)))
        h = h + F.silu(self.gn_res(_fast_conv1d(h, self.conv_res)))
        if self.conv_res2 is not None and self.gn_res2 is not None:
            h = h + F.silu(self.gn_res2(_fast_conv1d(h, self.conv_res2)))
        h = F.silu(self.gn3(_fast_conv1d(h, self.conv3)))
        h = h.reshape(bsz, steps, self.flat_dim)
        return self.proj(h)


_EMA_MATRIX_CACHE: dict[tuple[int, float, torch.device], torch.Tensor] = {}


def _get_ema_matrices(steps: int, alpha: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Cached [T, T] lower-triangular Toeplitz EMA matrix + [T] init decay vector (cuBLAS GEMM: ~1000x faster than non-cuDNN conv1d)."""
    key = (steps, round(alpha, 8), device)
    cached = _EMA_MATRIX_CACHE.get(key)
    if cached is None:
        with torch.inference_mode(False), torch.no_grad():
            decay = 1.0 - alpha
            idx = torch.arange(steps, device=device, dtype=torch.float32)
            diff = idx[:, None] - idx[None, :]  # [T, T]
            mask = diff >= 0
            mat = torch.where(mask, alpha * torch.pow(torch.tensor(decay, device=device), diff.clamp_min(0)), torch.zeros_like(diff))
            init_dec = torch.pow(torch.tensor(decay, device=device), idx + 1.0)
            packed = torch.cat((mat, init_dec.unsqueeze(1)), dim=1)
        _EMA_MATRIX_CACHE[key] = packed
        cached = packed
    return cached[:, :steps], cached[:, steps]


def _causal_ema_sequence(x: torch.Tensor, init_state: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact causal 1-pole EMA: s_t = (1 - a) * s_{t-1} + a * x_t.

    Uses 3 scalar ops when T == 1 (clean ONNX export) and fast cuBLAS matmul when T > 1.
    """
    steps = x.shape[1]
    decay = 1.0 - alpha
    if steps == 1:
        next_state = decay * init_state + alpha * x[:, 0, :]
        return next_state.unsqueeze(1), next_state

    mat, init_dec = _get_ema_matrices(steps, alpha, x.device)
    # mat: [T, T], x: [B, T, D] -> torch.matmul broadcasts cleanly to [B, T, D] in 1 cuBLAS GEMM!
    seq = torch.matmul(mat.to(x.dtype), x) + init_dec.to(x.dtype).view(1, steps, 1) * init_state.unsqueeze(1)
    return seq, seq[:, -1, :]


class FrozenGeneralDtdBackbone(nn.Module):
    """Permanently frozen 288x3 general DTD split into shared (L0-L1) + near-end (L2) + classifier."""

    def __init__(self, config: SpeakerDtdConfig):
        super().__init__()
        if config.gru_layers != 3:
            raise ValueError(f"FrozenGeneralDtdBackbone requires gru_layers == 3, got {config.gru_layers}")
        self.config = config
        self.frontend = FixedComplexFilterbank(config)
        feature_size = config.frequency_bands * 5
        self.input_projection = nn.Sequential(
            nn.Linear(feature_size, config.projection_size),
            nn.LayerNorm(config.projection_size),
            nn.SiLU(),
            nn.Dropout(config.dropout),
        )
        self.shared_gru = nn.GRU(
            input_size=config.projection_size,
            hidden_size=config.hidden_size,
            num_layers=2,
            dropout=0.0,
            batch_first=True,
        )
        self.near_gru = nn.GRU(
            input_size=config.hidden_size,
            hidden_size=config.hidden_size,
            num_layers=1,
            dropout=0.0,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(config.hidden_size),
            nn.Linear(config.hidden_size, config.hidden_size // 2),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size // 2, 1),
        )
        self._freeze()

    def _freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad = False
        super().train(False)

    def train(self, mode: bool = True) -> FrozenGeneralDtdBackbone:
        return super().train(False)

    def load_from_candidate_checkpoint(self, checkpoint_path: str | Path) -> dict[str, object]:
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        src = ckpt["model_state"]
        mapped: dict[str, torch.Tensor] = {}
        for key, value in src.items():
            if key.startswith("temporal."):
                suffix = key[len("temporal.") :]
                if suffix.endswith("_l0") or suffix.endswith("_l1"):
                    mapped[f"shared_gru.{suffix}"] = value
                elif suffix.endswith("_l2"):
                    mapped[f"near_gru.{suffix[:-3]}_l0"] = value
                else:
                    raise KeyError(f"Unexpected temporal key in checkpoint: {key}")
            else:
                mapped[key] = value
        incompatible = self.load_state_dict(mapped, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"State dict mismatch: {incompatible}")
        self._freeze()
        return {
            "epoch": ckpt.get("epoch"),
            "decision_threshold": ckpt.get("decision_threshold"),
            "model_config": ckpt.get("model_config"),
        }

    def initial_state(self, batch_size: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(3, batch_size, self.config.hidden_size, device=device, dtype=dtype)

    def forward(
        self,
        microphone: torch.Tensor,
        render: torch.Tensor,
        state_near: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features, mic_log_power = self.frontend(microphone, render)
        projected = self.input_projection(features)
        if state_near is None:
            s01 = None
            s2 = None
        else:
            s01 = state_near[:2].contiguous()
            s2 = state_near[2:3].contiguous()
        h_mid, next_s01 = self.shared_gru(projected, s01)
        near_enc, next_s2 = self.near_gru(h_mid, s2)
        next_state_near = torch.cat((next_s01, next_s2), dim=0)
        logit_near = self.classifier(near_enc).squeeze(-1)
        return logit_near, next_state_near, projected, h_mid, mic_log_power


class ResidualBottleneckFiLM(nn.Module):
    """Zero-initialized residual FiLM: h' = h * (1 + m * gamma) + m * beta."""

    def __init__(self, embedding_dim: int, bottleneck_dim: int, hidden_dim: int, num_stages: int, dropout: float = 0.25):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages
        self.fc1 = nn.Linear(embedding_dim + 1, bottleneck_dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(bottleneck_dim, num_stages * 2 * hidden_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, speaker_embedding: torch.Tensor, has_speaker: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        cond_in = torch.cat((speaker_embedding, has_speaker), dim=-1)
        raw = self.fc2(self.drop(self.act(self.fc1(cond_in))))
        gate = has_speaker.unsqueeze(-1)  # [B, 1, 1]
        chunks = raw.view(raw.shape[0], self.num_stages, 2, self.hidden_dim)
        stages: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx in range(self.num_stages):
            gamma = chunks[:, idx, 0, :].unsqueeze(1) * gate
            beta = chunks[:, idx, 1, :].unsqueeze(1) * gate
            stages.append((gamma, beta))
        return stages


class SpeakerConditionedDtd(nn.Module):
    """Permanently frozen 288x3 general DTD + causal-normalized Mel/FreqConv bypass + speaker branch."""

    def __init__(self, config: SpeakerDtdConfig | None = None):
        super().__init__()
        self.config = config or SpeakerDtdConfig()
        self.backbone = FrozenGeneralDtdBackbone(self.config)

        spk_dim = self.config.speaker_hidden_size
        self.mel_frontend: FrozenKaldiMelFilterbank | None = None
        self.mel10_frontend: FrozenKaldiMel10ms | None = None
        self.deecho_net: nn.Module | None = None
        self.resnet2d_stem: CausalResNet2DStem | None = None
        self.freq_stem: FreqConvStem | None = None
        self.ver_fuse: nn.Module | None = None
        self.pool_merge: nn.Module | None = None
        self.spk_head: nn.Module | None = None
        self.enc_norm: nn.Module | None = None
        self.tstp_norm: nn.Module | None = None
        self.cos_scale_pool: nn.Parameter | None = None
        self.cos_scale_med: nn.Parameter | None = None

        if self.config.speaker_arch == "arch_f":
            # M0.5 Breakthrough Architecture (10ms Causal 2D-ResNet + Supervised Spectral De-Echo + Causal TSTP)
            self.mel10_frontend = FrozenKaldiMel10ms(
                sample_rate=self.config.sample_rate,
                frame_length=400,
                hop_length=160,
                fft_size=512,
                num_bins=self.config.frequency_bands,
            )
            deecho_in = self.config.hidden_size + self.config.projection_size + self.config.frequency_bands * 4
            self.deecho_net = nn.Sequential(
                nn.LayerNorm(deecho_in),
                nn.Linear(deecho_in, 192),
                nn.SiLU(),
                nn.Linear(192, self.config.frequency_bands),
            )
            self.resnet2d_stem = CausalResNet2DStem(in_channels=4, out_dim=256)
            enc_in_dim = self.config.hidden_size + self.config.projection_size + 256
            self.speaker_fuse = nn.Sequential(
                nn.LayerNorm(enc_in_dim),
                nn.Linear(enc_in_dim, spk_dim),
                nn.SiLU(),
                nn.Dropout(self.config.speaker_dropout),
            )
            self.spk_gru0 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
            self.spk_drop = nn.Dropout(self.config.speaker_dropout)
            self.spk_gru1 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
            self.enc_norm = nn.LayerNorm(spk_dim)
            self.tstp_norm = nn.LayerNorm(spk_dim * 3)
            self.emb_proj = nn.Linear(spk_dim * 3, self.config.speaker_embedding_dim)
            self.film = None
            self.cos_scale_pool = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
            self.cos_scale_med = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
            self.spk_head = nn.Sequential(
                nn.LayerNorm(spk_dim + self.config.speaker_embedding_dim + 3),
                nn.Linear(spk_dim + self.config.speaker_embedding_dim + 3, 128),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(128, 1),
            )
        elif self.config.speaker_arch == "arch_e_dual":
            # Option A Dual-Tap Fusion Architecture (Contract v2.1):
            # - Frozen 288x3 general DTD runs strictly on CaptureBeforeAec + Render (0.0000 p_near regression)
            # - Frozen 80-bin triangular Kaldi Mel on CaptureAfterAec, CaptureBeforeAec, and Render
            # - Dual p_near-gated speech-only causal CMN (state_cmn [B, 162]: post + mic, zero 30-min drift!)
            # - Explicit per-bin AEC/NS attenuation map (post - mic) + pre-AEC SER map (mic - ren)
            # - Seamless has_after_aec=0 pre-AEC fallback when AEC is disabled / timeline unavailable
            # - Rich FreqConvStem(7 -> 256) + residual 256x2 condition-free GRU + dual-timescale pooling + HeadS
            self.mel_frontend = FrozenKaldiMelFilterbank(
                sample_rate=self.config.sample_rate,
                fft_size=512,
                hop_length=self.config.hop_length,
                num_bins=self.config.frequency_bands,
            )
            stem_ch = 7 if self.config.mic_norm_mode == "freq_ema_cmn" else 5
            self.freq_stem = FreqConvStem(in_channels=stem_ch, out_dim=256, rich=True)
            enc_in_dim = self.config.hidden_size + self.config.projection_size + 256
            self.speaker_fuse = nn.Sequential(
                nn.LayerNorm(enc_in_dim),
                nn.Linear(enc_in_dim, spk_dim),
                nn.SiLU(),
                nn.Dropout(self.config.speaker_dropout),
            )
            self.spk_gru0 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
            self.spk_drop = nn.Dropout(self.config.speaker_dropout)
            self.spk_gru1 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
            self.enc_norm = nn.LayerNorm(spk_dim)
            self.emb_proj = nn.Linear(spk_dim, self.config.speaker_embedding_dim)
            self.film = None
            self.cos_scale_pool = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
            self.cos_scale_med = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
            self.spk_head = nn.Sequential(
                nn.LayerNorm(spk_dim + self.config.speaker_embedding_dim + 3),
                nn.Linear(spk_dim + self.config.speaker_embedding_dim + 3, 128),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(128, 1),
            )
        elif self.config.speaker_arch == "arch_e":
            # M0.5 Echo-Aware Voiceprint Architecture v2 (zero FiLM memorization pathway!):
            # - Frozen 80-bin triangular Kaldi Mel on BOTH mic & render
            # - p_near-gated speech-only causal CMN (zero silence/echo poisoning, zero 30-min drift!)
            # - Render-activity gated ren_cmvn & mel_ratio (zero ST-vs-DT offset shift!)
            # - Rich FreqConvStem(4 -> 224) + 2-layer residual 256x2 condition-free Voiceprint Encoder GRU -> z_emb [256]
            # - Dual-timescale p_near-gated causal pooling: z_fast (a=0.18, ~110ms) + z_med (a=0.06, ~320ms)
            # - Geometric tri-cosine + Hadamard verifier HeadS -> logit_spk
            self.mel_frontend = FrozenKaldiMelFilterbank(
                sample_rate=self.config.sample_rate,
                fft_size=512,
                hop_length=self.config.hop_length,
                num_bins=self.config.frequency_bands,
            )
            stem_ch = 4 if self.config.mic_norm_mode == "freq_ema_cmn" else 3
            self.freq_stem = FreqConvStem(in_channels=stem_ch, out_dim=224, rich=True)
            enc_in_dim = self.config.hidden_size + self.config.projection_size + 224
            self.speaker_fuse = nn.Sequential(
                nn.LayerNorm(enc_in_dim),
                nn.Linear(enc_in_dim, spk_dim),
                nn.SiLU(),
                nn.Dropout(self.config.speaker_dropout),
            )
            self.spk_gru0 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
            self.spk_drop = nn.Dropout(self.config.speaker_dropout)
            self.spk_gru1 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
            self.enc_norm = nn.LayerNorm(spk_dim)
            self.emb_proj = nn.Linear(spk_dim, self.config.speaker_embedding_dim)
            self.film = None
            self.cos_scale_pool = nn.Parameter(torch.tensor(6.0, dtype=torch.float32))
            self.cos_scale_med = nn.Parameter(torch.tensor(8.0, dtype=torch.float32))
            self.spk_head = nn.Sequential(
                nn.LayerNorm(spk_dim + self.config.speaker_embedding_dim + 3),
                nn.Linear(spk_dim + self.config.speaker_embedding_dim + 3, 128),
                nn.SiLU(),
                nn.Dropout(0.25),
                nn.Linear(128, 1),
            )
        elif self.config.speaker_arch == "arch_d":
            # M0.5 Dual-Role Architecture:
            # - Frozen 80-bin triangular Kaldi Mel + FreqConvStem (192-d)
            # - L0 (spk_gru0): e_spk-INDEPENDENT acoustic voiceprint encoder -> z_emb [256]
            # - L1 (spk_gru1): target-conditioned verifier consuming [h_enc, z_emb*e_spk, cos] + Residual FiLM
            self.mel_frontend = FrozenKaldiMelFilterbank(
                sample_rate=self.config.sample_rate,
                fft_size=512,
                hop_length=self.config.hop_length,
                num_bins=self.config.frequency_bands,
            )
            stem_ch = 2 if self.config.mic_norm_mode == "freq_ema_cmn" else 1
            self.freq_stem = FreqConvStem(in_channels=stem_ch, out_dim=192)
            enc_in_dim = self.config.hidden_size + self.config.projection_size + 192
            self.speaker_fuse = nn.Sequential(
                nn.LayerNorm(enc_in_dim),
                nn.Linear(enc_in_dim, spk_dim),
                nn.SiLU(),
                nn.Dropout(self.config.speaker_dropout),
            )
            self.spk_gru0 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
            self.spk_drop = nn.Dropout(self.config.speaker_dropout)
            self.emb_proj = nn.Linear(spk_dim, self.config.speaker_embedding_dim)

            ver_in_dim = spk_dim + self.config.speaker_embedding_dim + 1
            self.ver_fuse = nn.Sequential(
                nn.LayerNorm(ver_in_dim),
                nn.Linear(ver_in_dim, spk_dim),
                nn.SiLU(),
                nn.Dropout(self.config.speaker_dropout),
            )
            self.film = ResidualBottleneckFiLM(
                self.config.speaker_embedding_dim,
                self.config.film_bottleneck,
                spk_dim,
                num_stages=1,
                dropout=0.25,
            )
            self.spk_gru1 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
            self.spk_head = nn.Sequential(
                nn.LayerNorm(spk_dim + 1),
                nn.Linear(spk_dim + 1, spk_dim // 2),
                nn.SiLU(),
                nn.Dropout(self.config.speaker_dropout),
                nn.Linear(spk_dim // 2, 1),
            )
        else:
            # Legacy M0 architectures (arch_a / arch_b / arch_c / probe_linear) retained for full reproducibility
            mic_extra_dim = (
                self.config.frequency_bands
                if self.config.mic_norm_mode == "freq_cmvn"
                else (self.config.frequency_bands * 2 if self.config.mic_norm_mode == "freq_ema_cmn" else 0)
            )
            fuse_in_dim = self.config.hidden_size + self.config.projection_size + mic_extra_dim
            self.speaker_fuse = nn.Sequential(
                nn.LayerNorm(fuse_in_dim),
                nn.Linear(fuse_in_dim, spk_dim),
                nn.SiLU(),
                nn.Dropout(self.config.speaker_dropout),
            )
            if self.config.speaker_arch == "arch_a":
                self.film = ResidualBottleneckFiLM(self.config.speaker_embedding_dim, self.config.film_bottleneck, spk_dim, num_stages=2)
                self.spk_gru0 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
                self.spk_drop = nn.Dropout(self.config.speaker_dropout)
                self.spk_gru1 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
            elif self.config.speaker_arch == "arch_b":
                self.film = ResidualBottleneckFiLM(self.config.speaker_embedding_dim, self.config.film_bottleneck, spk_dim, num_stages=1)
                self.spk_gru0 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
                self.spk_drop = nn.Identity()
                self.spk_gru1 = None
            elif self.config.speaker_arch == "arch_c":
                self.film = ResidualBottleneckFiLM(self.config.speaker_embedding_dim, self.config.film_bottleneck, spk_dim, num_stages=1)
                self.spk_gru0 = nn.GRU(spk_dim, spk_dim, num_layers=1, batch_first=True)
                self.spk_drop = nn.Dropout(self.config.speaker_dropout)
                self.spk_gru1 = None
                self.pool_merge = nn.Sequential(
                    nn.LayerNorm(spk_dim * 2),
                    nn.Linear(spk_dim * 2, spk_dim),
                    nn.SiLU(),
                    nn.Dropout(self.config.speaker_dropout),
                )
            elif self.config.speaker_arch == "probe_linear":
                self.film = None
                self.spk_gru0 = None
                self.spk_drop = nn.Identity()
                self.spk_gru1 = None
            else:
                raise ValueError(f"Unsupported speaker_arch: {self.config.speaker_arch}")

            self.emb_proj = nn.Linear(spk_dim, self.config.speaker_embedding_dim)
            if self.config.speaker_arch != "probe_linear":
                self.spk_head = nn.Sequential(
                    nn.LayerNorm(spk_dim + 1),
                    nn.Linear(spk_dim + 1, spk_dim // 2),
                    nn.SiLU(),
                    nn.Dropout(self.config.speaker_dropout),
                    nn.Linear(spk_dim // 2, 1),
                )

        self.cos_scale = nn.Parameter(torch.tensor(float(self.config.cos_init_scale), dtype=torch.float32))
        self.cos_bias = nn.Parameter(torch.tensor(float(self.config.cos_init_bias), dtype=torch.float32))

    def load_frozen_backbone(self, checkpoint_path: str | Path) -> dict[str, object]:
        return self.backbone.load_from_candidate_checkpoint(checkpoint_path)

    def train(self, mode: bool = True) -> SpeakerConditionedDtd:
        super().train(mode)
        self.backbone.train(False)
        return self

    def initial_states(
        self,
        batch_size: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        ref = next(self.parameters())
        dev = torch.device(device) if device is not None else ref.device
        dt = dtype or ref.dtype
        state_near = self.backbone.initial_state(batch_size, device=dev, dtype=dt)
        state_spk = torch.zeros(self.config.speaker_state_layers, batch_size, self.config.speaker_hidden_size, device=dev, dtype=dt)
        state_cmn = (
            torch.zeros(batch_size, self.config.cmn_state_dim, device=dev, dtype=dt)
            if self.config.uses_cmn_state
            else None
        )
        return state_near, state_spk, state_cmn

    def _compute_mic_bypass(
        self,
        mic_spec: torch.Tensor,
        state_cmn: torch.Tensor | None,
        *,
        as_channels: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        mode = self.config.mic_norm_mode
        if mode == "none" and not as_channels:
            return None, None
        mean_f = mic_spec.mean(dim=-1, keepdim=True)
        var_f = (mic_spec - mean_f).square().mean(dim=-1, keepdim=True)
        freq_cmvn = (mic_spec - mean_f) / torch.sqrt(var_f + 1e-5)
        if mode != "freq_ema_cmn":
            return (freq_cmvn.unsqueeze(2) if as_channels else freq_cmvn), None
        if state_cmn is None:
            state_cmn = torch.zeros(mic_spec.shape[0], self.config.frequency_bands, device=mic_spec.device, dtype=mic_spec.dtype)
        ema_seq, next_cmn = _causal_ema_sequence(mic_spec, state_cmn, self.config.ema_cmn_alpha)
        time_cmn = ((mic_spec - ema_seq) / 4.0).clamp(-5.0, 5.0)
        if as_channels:
            return torch.stack((freq_cmvn, time_cmn), dim=2), next_cmn  # [B, T, 2, 80]
        return torch.cat((freq_cmvn, time_cmn), dim=-1), next_cmn

    def encode_arch_f(
        self,
        microphone: torch.Tensor,
        render: torch.Tensor,
        state_near: torch.Tensor | None = None,
        state_spk: torch.Tensor | None = None,
        state_cmn: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Condition-free encoder for arch_f: 10ms Kaldi Mel -> De-Echo -> Causal 2D-ResNet -> 256x2 GRU -> Causal TSTP."""
        assert self.mel10_frontend is not None and self.deecho_net is not None and self.resnet2d_stem is not None
        assert self.spk_gru0 is not None and self.spk_gru1 is not None and self.enc_norm is not None and self.tstp_norm is not None

        batch = microphone.shape[0]
        logit_near, next_state_near, projected, h_mid, _ = self.backbone(microphone, render, state_near)
        projected = projected.detach()
        h_mid = h_mid.detach()
        p_near_det = torch.sigmoid(logit_near).detach()

        if state_spk is None:
            state_spk = torch.zeros(
                self.config.speaker_state_layers,
                batch,
                self.config.speaker_hidden_size,
                device=microphone.device,
                dtype=microphone.dtype,
            )
        if state_cmn is None:
            state_cmn = torch.zeros(batch, self.config.cmn_state_dim, device=microphone.device, dtype=microphone.dtype)

        mic_mel = self.mel10_frontend(microphone).detach()  # [B, 2T, 80]
        ren_mel = self.mel10_frontend(render).detach()  # [B, 2T, 80]
        p_near_2 = p_near_det.repeat_interleave(2, dim=1)
        h_mid_2 = h_mid.repeat_interleave(2, dim=1)
        proj_2 = projected.repeat_interleave(2, dim=1)

        mean_f = mic_mel.mean(dim=-1, keepdim=True)
        var_f = (mic_mel - mean_f).square().mean(dim=-1, keepdim=True)
        freq_cmvn = (mic_mel - mean_f) / torch.sqrt(var_f + 1e-5)

        w_cmn = p_near_2.unsqueeze(-1).to(mic_mel.dtype)
        cmn_packed_in = torch.cat((w_cmn * mic_mel, w_cmn), dim=-1)
        cmn_ema, next_cmn_81 = _causal_ema_sequence(cmn_packed_in, state_cmn[:, :81], alpha=0.01)
        speech_mean = (cmn_ema[:, :, :80] + 0.05 * mean_f) / (cmn_ema[:, :, 80:81] + 0.05)
        time_cmn = ((mic_mel - speech_mean) / 4.0).clamp(-5.0, 5.0)

        ren_mean = ren_mel.mean(dim=-1, keepdim=True)
        ren_std = torch.sqrt((ren_mel - ren_mean).square().mean(dim=-1, keepdim=True) + 1e-5)
        ren_act = torch.sigmoid((ren_mean + 11.0) * 2.0)
        ren_cmvn = ((ren_mel - ren_mean) / ren_std) * ren_act
        mel_ratio = ((mic_mel - ren_mel) / 6.0).clamp(-3.0, 3.0) * ren_act

        deecho_in = torch.cat((h_mid_2, proj_2, freq_cmvn, time_cmn, ren_cmvn, mel_ratio), dim=-1)
        delta_mel = 6.0 * torch.tanh(self.deecho_net(deecho_in))
        clean_mel_hat = mic_mel + delta_mel

        c_mean = clean_mel_hat.mean(dim=-1, keepdim=True)
        c_std = torch.sqrt((clean_mel_hat - c_mean).square().mean(dim=-1, keepdim=True) + 1e-5)
        clean_cmvn = (clean_mel_hat - c_mean) / c_std
        clean_tcmn = ((clean_mel_hat - speech_mean) / 4.0).clamp(-5.0, 5.0)

        spec4 = torch.stack((clean_cmvn, clean_tcmn, freq_cmvn, mel_ratio), dim=1)

        if self.training and spec4.shape[2] > 2:
            bsz_m = spec4.shape[0]
            do_mask = torch.rand(bsz_m, device=spec4.device) < 0.35
            if torch.any(do_mask):
                spec4 = spec4.clone()
                widths = torch.randint(2, 10, (bsz_m,), device=spec4.device)
                starts = torch.randint(0, self.config.frequency_bands - 10, (bsz_m,), device=spec4.device)
                f_idx = torch.arange(self.config.frequency_bands, device=spec4.device).view(1, 1, 1, -1)
                f_mask = do_mask.view(bsz_m, 1, 1, 1) & (f_idx >= starts.view(bsz_m, 1, 1, 1)) & (f_idx < (starts + widths).view(bsz_m, 1, 1, 1))
                spec4[:, :3] = spec4[:, :3].masked_fill(f_mask, 0.0)

        ring_flat = state_spk[6:51].permute(1, 0, 2).reshape(batch, CausalResNet2DStem.RING_FLOATS)
        conv_feat, next_ring = self.resnet2d_stem(spec4, ring_flat)
        next_ring_rows = next_ring.view(batch, 45, 256).permute(1, 0, 2)

        enc_in = self.speaker_fuse(torch.cat((h_mid, projected, conv_feat), dim=-1))
        h0, s0 = self.spk_gru0(enc_in, state_spk[0:1].contiguous())
        h1, s1 = self.spk_gru1(self.spk_drop(h0), state_spk[1:2].contiguous())
        h_enc = self.enc_norm(h0 + h1)

        w_t = p_near_det.unsqueeze(-1).to(h_enc.dtype)
        tstp_in = torch.cat((w_t * h_enc, w_t * h_enc.square(), w_t), dim=-1)
        tstp_init = torch.cat((state_spk[2], state_spk[3], state_cmn[:, 81:82]), dim=-1)
        tstp_ema, next_tstp = _causal_ema_sequence(tstp_in, tstp_init, alpha=0.08)
        s1_seq = tstp_ema[:, :, :256]
        s2_seq = tstp_ema[:, :, 256:512]
        sw_seq = tstp_ema[:, :, 512:513]
        denom = sw_seq + 1e-4
        mu_seq = s1_seq / denom
        var_seq = (s2_seq / denom - mu_seq.square()).clamp_min(1e-4)
        std_seq = torch.sqrt(var_seq)

        next_s1 = next_tstp[:, :256].unsqueeze(0)
        next_s2 = next_tstp[:, 256:512].unsqueeze(0)
        next_sw = next_tstp[:, 512:513]
        next_state_cmn = torch.cat((next_cmn_81, next_sw), dim=-1)

        z_raw = self.emb_proj(self.tstp_norm(torch.cat((h_enc, mu_seq, std_seq), dim=-1)))
        z_emb = z_raw / z_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

        gated_z = z_emb * w_t.to(z_emb.dtype)
        fast_raw, next_fast = _causal_ema_sequence(gated_z, state_spk[4], alpha=0.18)
        med_raw, next_med = _causal_ema_sequence(gated_z, state_spk[5], alpha=0.06)
        z_fast = fast_raw / fast_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        z_med = med_raw / med_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

        next_state_spk = torch.cat(
            (s0, s1, next_s1, next_s2, next_fast.unsqueeze(0), next_med.unsqueeze(0), next_ring_rows),
            dim=0,
        )
        return logit_near, h_enc, z_emb, z_fast, z_med, p_near_det, clean_mel_hat, next_state_near, next_state_spk, next_state_cmn

    def encode_arch_e_dual(
        self,
        microphone: torch.Tensor,
        render: torch.Tensor,
        microphone_after_aec: torch.Tensor | None = None,
        has_after_aec: torch.Tensor | None = None,
        state_near: torch.Tensor | None = None,
        state_spk: torch.Tensor | None = None,
        state_cmn: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Condition-free dual-tap voiceprint encoder consuming CaptureAfterAec + CaptureBeforeAec + Render + h_mid."""
        assert self.mel_frontend is not None and self.freq_stem is not None
        assert self.spk_gru0 is not None and self.spk_gru1 is not None and self.enc_norm is not None

        batch = microphone.shape[0]
        logit_near, next_state_near, projected, h_mid, _ = self.backbone(microphone, render, state_near)
        projected = projected.detach()
        h_mid = h_mid.detach()

        if state_spk is None:
            state_spk = torch.zeros(
                self.config.speaker_state_layers,
                batch,
                self.config.speaker_hidden_size,
                device=microphone.device,
                dtype=microphone.dtype,
            )

        p_near_det = torch.sigmoid(logit_near).detach()  # [B, T]
        mic_mel = self.mel_frontend(microphone).detach()  # [B, T, 80]
        ren_mel = self.mel_frontend(render).detach()  # [B, T, 80]
        if microphone_after_aec is None:
            post_mel_raw = mic_mel
            has_aec_2d = (
                torch.zeros(batch, 1, device=mic_mel.device, dtype=mic_mel.dtype)
                if has_after_aec is None
                else has_after_aec.view(batch, 1).to(mic_mel.dtype)
            )
        else:
            post_mel_raw = self.mel_frontend(microphone_after_aec).detach()
            has_aec_2d = (
                torch.ones(batch, 1, device=mic_mel.device, dtype=mic_mel.dtype)
                if has_after_aec is None
                else has_after_aec.view(batch, 1).to(mic_mel.dtype)
            )
        has_aec_3d = has_aec_2d.unsqueeze(1)  # [B, 1, 1]
        eff_post_mel = has_aec_3d * post_mel_raw + (1.0 - has_aec_3d) * mic_mel

        p_mean_f = eff_post_mel.mean(dim=-1, keepdim=True)
        p_var_f = (eff_post_mel - p_mean_f).square().mean(dim=-1, keepdim=True)
        # Gate post-AEC features by energy activity so AEC3/NS over-suppressed silence (~0.0002) never blows up CMVN or poisons CMN!
        post_act = torch.sigmoid((p_mean_f + 10.5) * 1.5)
        post_freq_cmvn = ((eff_post_mel - p_mean_f) / torch.sqrt(p_var_f + 1e-5)) * post_act

        m_mean_f = mic_mel.mean(dim=-1, keepdim=True)
        m_var_f = (mic_mel - m_mean_f).square().mean(dim=-1, keepdim=True)
        mic_freq_cmvn = (mic_mel - m_mean_f) / torch.sqrt(m_var_f + 1e-5)

        fb = self.config.frequency_bands
        if self.config.mic_norm_mode == "freq_ema_cmn":
            if state_cmn is None:
                state_cmn = torch.zeros(batch, self.config.cmn_state_dim, device=mic_mel.device, dtype=mic_mel.dtype)
            w_mic_cmn = p_near_det.unsqueeze(-1).to(mic_mel.dtype)
            w_post_cmn = w_mic_cmn * post_act
            both_packed = torch.cat((w_post_cmn * eff_post_mel, w_post_cmn, w_mic_cmn * mic_mel, w_mic_cmn), dim=-1)  # [B, T, 162]
            ema_both, next_state_cmn = _causal_ema_sequence(both_packed, state_cmn, self.config.ema_cmn_alpha)
            p_speech_mean = (ema_both[:, :, :fb] + 0.05 * p_mean_f) / (ema_both[:, :, fb : fb + 1] + 0.05)
            m_speech_mean = (ema_both[:, :, fb + 1 : 2 * fb + 1] + 0.05 * m_mean_f) / (ema_both[:, :, 2 * fb + 1 :] + 0.05)
            post_time_cmn = (((eff_post_mel - p_speech_mean) / 4.0).clamp(-5.0, 5.0)) * post_act
            mic_time_cmn = ((mic_mel - m_speech_mean) / 4.0).clamp(-5.0, 5.0)
            post_ch = torch.stack((post_freq_cmvn, post_time_cmn), dim=2)  # [B, T, 2, 80]
            mic_ch = torch.stack((mic_freq_cmvn, mic_time_cmn), dim=2)  # [B, T, 2, 80]
        else:
            next_state_cmn = None
            post_ch = post_freq_cmvn.unsqueeze(2)
            mic_ch = mic_freq_cmvn.unsqueeze(2)

        if self.training and post_ch.shape[1] > 1:
            bsz_m = post_ch.shape[0]
            f_idx = torch.arange(fb, device=post_ch.device).view(1, 1, 1, -1)
            do_p = torch.rand(bsz_m, device=post_ch.device) < 0.35
            if torch.any(do_p):
                post_ch = post_ch.clone()
                w_p = torch.randint(2, 11, (bsz_m,), device=post_ch.device)
                s_p = torch.randint(0, fb - 10, (bsz_m,), device=post_ch.device)
                m_p = do_p.view(bsz_m, 1, 1, 1) & (f_idx >= s_p.view(bsz_m, 1, 1, 1)) & (f_idx < (s_p + w_p).view(bsz_m, 1, 1, 1))
                post_ch = post_ch.masked_fill(m_p, 0.0)
            do_m = torch.rand(bsz_m, device=mic_ch.device) < 0.35
            if torch.any(do_m):
                mic_ch = mic_ch.clone()
                w_m = torch.randint(2, 11, (bsz_m,), device=mic_ch.device)
                s_m = torch.randint(0, fb - 10, (bsz_m,), device=mic_ch.device)
                m_m = do_m.view(bsz_m, 1, 1, 1) & (f_idx >= s_m.view(bsz_m, 1, 1, 1)) & (f_idx < (s_m + w_m).view(bsz_m, 1, 1, 1))
                mic_ch = mic_ch.masked_fill(m_m, 0.0)

        aec_ratio = (((eff_post_mel - mic_mel) / 6.0).clamp(-3.0, 3.0) * has_aec_3d).unsqueeze(2)
        ren_mean = ren_mel.mean(dim=-1, keepdim=True)
        ren_std = torch.sqrt((ren_mel - ren_mean).square().mean(dim=-1, keepdim=True) + 1e-5)
        ren_act = torch.sigmoid((ren_mean + 11.0) * 2.0)
        ren_cmvn = (((ren_mel - ren_mean) / ren_std) * ren_act).unsqueeze(2)
        mel_ratio = (((mic_mel - ren_mel) / 6.0).clamp(-3.0, 3.0) * ren_act).unsqueeze(2)
        stem_in = torch.cat((post_ch, mic_ch, aec_ratio, ren_cmvn, mel_ratio), dim=2)
        conv_feat = self.freq_stem(stem_in)

        enc_in = self.speaker_fuse(torch.cat((h_mid, projected, conv_feat), dim=-1))
        h0, s0 = self.spk_gru0(enc_in, state_spk[0:1].contiguous())
        h1, s1 = self.spk_gru1(self.spk_drop(h0), state_spk[1:2].contiguous())
        h_enc = self.enc_norm(h0 + h1)
        z_raw = self.emb_proj(h_enc).float()
        z_emb = z_raw / z_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

        gated_z = z_emb * p_near_det.unsqueeze(-1).float()
        fast_raw, next_fast = _causal_ema_sequence(gated_z, state_spk[2].float(), alpha=0.18)
        med_raw, next_med = _causal_ema_sequence(gated_z, state_spk[3].float(), alpha=0.06)
        z_fast = fast_raw / fast_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        z_med = med_raw / med_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        next_state_spk = torch.cat((s0.to(h_enc.dtype), s1.to(h_enc.dtype), next_fast.to(h_enc.dtype).unsqueeze(0), next_med.to(h_enc.dtype).unsqueeze(0)), dim=0)
        return logit_near, h_enc, z_emb, z_fast, z_med, p_near_det, next_state_near, next_state_spk, next_state_cmn

    def encode_arch_e(
        self,
        microphone: torch.Tensor,
        render: torch.Tensor,
        state_near: torch.Tensor | None = None,
        state_spk: torch.Tensor | None = None,
        state_cmn: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run condition-free frozen backbone + echo-aware voiceprint encoder for arch_e."""
        assert self.mel_frontend is not None and self.freq_stem is not None
        assert self.spk_gru0 is not None and self.spk_gru1 is not None and self.enc_norm is not None

        batch = microphone.shape[0]
        logit_near, next_state_near, projected, h_mid, _ = self.backbone(microphone, render, state_near)
        projected = projected.detach()
        h_mid = h_mid.detach()

        if state_spk is None:
            state_spk = torch.zeros(
                self.config.speaker_state_layers,
                batch,
                self.config.speaker_hidden_size,
                device=microphone.device,
                dtype=microphone.dtype,
            )

        p_near_det = torch.sigmoid(logit_near).detach()  # [B, T]
        mic_mel = self.mel_frontend(microphone).detach()  # [B, T, 80]
        ren_mel = self.mel_frontend(render).detach()  # [B, T, 80]

        mean_f = mic_mel.mean(dim=-1, keepdim=True)
        var_f = (mic_mel - mean_f).square().mean(dim=-1, keepdim=True)
        freq_cmvn = (mic_mel - mean_f) / torch.sqrt(var_f + 1e-5)

        if self.config.mic_norm_mode == "freq_ema_cmn":
            if state_cmn is None:
                state_cmn = torch.zeros(batch, self.config.cmn_state_dim, device=mic_mel.device, dtype=mic_mel.dtype)
            w_cmn = p_near_det.unsqueeze(-1).to(mic_mel.dtype)
            packed_in = torch.cat((w_cmn * mic_mel, w_cmn), dim=-1)
            ema_packed, next_state_cmn = _causal_ema_sequence(packed_in, state_cmn, self.config.ema_cmn_alpha)
            num_seq = ema_packed[:, :, : self.config.frequency_bands]
            den_seq = ema_packed[:, :, self.config.frequency_bands :]
            speech_mean = (num_seq + 0.05 * mean_f) / (den_seq + 0.05)
            time_cmn = ((mic_mel - speech_mean) / 4.0).clamp(-5.0, 5.0)
            mic_ch = torch.stack((freq_cmvn, time_cmn), dim=2)
        else:
            next_state_cmn = None
            mic_ch = freq_cmvn.unsqueeze(2)

        if self.training and mic_ch.shape[1] > 1:
            bsz_m = mic_ch.shape[0]
            do_mask = torch.rand(bsz_m, device=mic_ch.device) < 0.40
            if torch.any(do_mask):
                mic_ch = mic_ch.clone()
                widths = torch.randint(2, 11, (bsz_m,), device=mic_ch.device)
                starts = torch.randint(0, self.config.frequency_bands - 10, (bsz_m,), device=mic_ch.device)
                f_idx = torch.arange(self.config.frequency_bands, device=mic_ch.device).view(1, 1, 1, -1)
                f_mask = do_mask.view(bsz_m, 1, 1, 1) & (f_idx >= starts.view(bsz_m, 1, 1, 1)) & (f_idx < (starts + widths).view(bsz_m, 1, 1, 1))
                mic_ch = mic_ch.masked_fill(f_mask, 0.0)

        ren_mean = ren_mel.mean(dim=-1, keepdim=True)
        ren_std = torch.sqrt((ren_mel - ren_mean).square().mean(dim=-1, keepdim=True) + 1e-5)
        ren_act = torch.sigmoid((ren_mean + 11.0) * 2.0)
        ren_cmvn = (((ren_mel - ren_mean) / ren_std) * ren_act).unsqueeze(2)
        mel_ratio = (((mic_mel - ren_mel) / 6.0).clamp(-3.0, 3.0) * ren_act).unsqueeze(2)
        stem_in = torch.cat((mic_ch, ren_cmvn, mel_ratio), dim=2)
        conv_feat = self.freq_stem(stem_in)

        enc_in = self.speaker_fuse(torch.cat((h_mid, projected, conv_feat), dim=-1))
        h0, s0 = self.spk_gru0(enc_in, state_spk[0:1].contiguous())
        h1, s1 = self.spk_gru1(self.spk_drop(h0), state_spk[1:2].contiguous())
        h_enc = self.enc_norm(h0 + h1)
        z_raw = self.emb_proj(h_enc).float()
        z_emb = z_raw / z_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

        gated_z = z_emb * p_near_det.unsqueeze(-1).float()
        fast_raw, next_fast = _causal_ema_sequence(gated_z, state_spk[2].float(), alpha=0.18)
        med_raw, next_med = _causal_ema_sequence(gated_z, state_spk[3].float(), alpha=0.06)
        z_fast = fast_raw / fast_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        z_med = med_raw / med_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        next_state_spk = torch.cat((s0.to(h_enc.dtype), s1.to(h_enc.dtype), next_fast.to(h_enc.dtype).unsqueeze(0), next_med.to(h_enc.dtype).unsqueeze(0)), dim=0)
        return logit_near, h_enc, z_emb, z_fast, z_med, p_near_det, next_state_near, next_state_spk, next_state_cmn

    def score_arch_e_head(
        self,
        h_enc: torch.Tensor,
        z_emb: torch.Tensor,
        z_fast: torch.Tensor,
        z_med: torch.Tensor,
        speaker_embedding: torch.Tensor,
        has_speaker: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.spk_head is not None and self.cos_scale_pool is not None and self.cos_scale_med is not None
        if has_speaker.ndim == 1:
            has_speaker = has_speaker.unsqueeze(-1)
        hs_f = has_speaker.float()
        emb_f = speaker_embedding.float()
        emb_norm = emb_f.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        e_spk = (emb_f / emb_norm) * hs_f
        e_exp = e_spk.unsqueeze(1)
        z_e = z_emb.float()
        z_f = z_fast.float()
        z_m = z_med.float()
        cos_inst = (z_e * e_exp).sum(dim=-1)
        cos_fast = (z_f * e_exp).sum(dim=-1)
        cos_med = (z_m * e_exp).sum(dim=-1)
        cos_sim = 0.5 * (cos_fast + cos_med)
        elem_prod = (0.5 * (z_f + z_m)) * e_exp
        cos_logit = self.cos_scale * cos_inst + self.cos_scale_pool * cos_fast + self.cos_scale_med * cos_med + self.cos_bias
        head_in = torch.cat(
            (self.spk_drop(h_enc).float(), elem_prod, cos_inst.unsqueeze(-1), cos_fast.unsqueeze(-1), cos_med.unsqueeze(-1)),
            dim=-1,
        )
        logit_spk = cos_logit + self.spk_head(head_in.to(h_enc.dtype)).float().squeeze(-1)
        return logit_spk, cos_sim

    def forward(
        self,
        microphone: torch.Tensor,
        render: torch.Tensor,
        speaker_embedding: torch.Tensor,
        has_speaker: torch.Tensor,
        state_near: torch.Tensor | None = None,
        state_spk: torch.Tensor | None = None,
        state_cmn: torch.Tensor | None = None,
        microphone_after_aec: torch.Tensor | None = None,
        has_after_aec: torch.Tensor | None = None,
    ) -> SpeakerDtdOutput:
        batch = microphone.shape[0]
        if has_speaker.ndim == 1:
            has_speaker = has_speaker.unsqueeze(-1)

        if self.config.speaker_arch == "arch_e_dual":
            logit_near, h_enc, z_emb, z_fast, z_med, _, next_state_near, next_state_spk, next_state_cmn = self.encode_arch_e_dual(
                microphone,
                render,
                microphone_after_aec=microphone_after_aec,
                has_after_aec=has_after_aec,
                state_near=state_near,
                state_spk=state_spk,
                state_cmn=state_cmn,
            )
            logit_spk, cos_sim = self.score_arch_e_head(h_enc, z_emb, z_fast, z_med, speaker_embedding, has_speaker)
            p_near = torch.sigmoid(logit_near)
            p_spk = torch.sigmoid(logit_spk)
            p_target = p_near * p_spk * has_speaker
            return SpeakerDtdOutput(
                logit_near=logit_near,
                p_near=p_near,
                logit_spk=logit_spk,
                p_spk=p_spk,
                p_target=p_target,
                z_emb=z_emb,
                cos_sim=cos_sim,
                state_near=next_state_near,
                state_spk=next_state_spk,
                state_cmn=next_state_cmn,
            )

        if self.config.speaker_arch == "arch_f":
            logit_near, h_enc, z_emb, z_fast, z_med, _, clean_mel_hat, next_state_near, next_state_spk, next_state_cmn = self.encode_arch_f(
                microphone, render, state_near=state_near, state_spk=state_spk, state_cmn=state_cmn
            )
            logit_spk, cos_sim = self.score_arch_e_head(h_enc, z_emb, z_fast, z_med, speaker_embedding, has_speaker)
            p_near = torch.sigmoid(logit_near)
            p_spk = torch.sigmoid(logit_spk)
            p_target = p_near * p_spk * has_speaker
            return SpeakerDtdOutput(
                logit_near=logit_near,
                p_near=p_near,
                logit_spk=logit_spk,
                p_spk=p_spk,
                p_target=p_target,
                z_emb=z_emb,
                cos_sim=cos_sim,
                state_near=next_state_near,
                state_spk=next_state_spk,
                state_cmn=next_state_cmn,
                clean_mel_hat=clean_mel_hat,
            )

        if self.config.speaker_arch == "arch_e":
            logit_near, h_enc, z_emb, z_fast, z_med, _, next_state_near, next_state_spk, next_state_cmn = self.encode_arch_e(
                microphone, render, state_near=state_near, state_spk=state_spk, state_cmn=state_cmn
            )
            logit_spk, cos_sim = self.score_arch_e_head(h_enc, z_emb, z_fast, z_med, speaker_embedding, has_speaker)
            p_near = torch.sigmoid(logit_near)
            p_spk = torch.sigmoid(logit_spk)
            p_target = p_near * p_spk * has_speaker
            return SpeakerDtdOutput(
                logit_near=logit_near,
                p_near=p_near,
                logit_spk=logit_spk,
                p_spk=p_spk,
                p_target=p_target,
                z_emb=z_emb,
                cos_sim=cos_sim,
                state_near=next_state_near,
                state_spk=next_state_spk,
                state_cmn=next_state_cmn,
            )

        emb_norm = speaker_embedding.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
        e_spk = (speaker_embedding / emb_norm) * has_speaker

        logit_near, next_state_near, projected, h_mid, mic_log_power = self.backbone(microphone, render, state_near)
        projected = projected.detach()
        h_mid = h_mid.detach()
        mic_log_power = mic_log_power.detach()

        if state_spk is None:
            state_spk = torch.zeros(
                self.config.speaker_state_layers,
                batch,
                self.config.speaker_hidden_size,
                device=microphone.device,
                dtype=microphone.dtype,
            )

        if self.config.speaker_arch == "arch_d":
            assert self.mel_frontend is not None and self.freq_stem is not None
            assert self.spk_gru0 is not None and self.spk_gru1 is not None
            assert self.ver_fuse is not None and self.film is not None and self.spk_head is not None

            mic_mel = self.mel_frontend(microphone).detach()
            mic_ch, next_state_cmn = self._compute_mic_bypass(mic_mel, state_cmn, as_channels=True)
            assert mic_ch is not None
            conv_feat = self.freq_stem(mic_ch)  # [B, T, 192]

            # Stage A: e_spk-INDEPENDENT acoustic voiceprint encoder
            enc_in = self.speaker_fuse(torch.cat((h_mid, projected, conv_feat), dim=-1))
            h_enc, s0 = self.spk_gru0(enc_in, state_spk[0:1].contiguous())
            z_raw = self.emb_proj(h_enc)
            z_emb = z_raw / z_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

            # Explicit geometric interaction with e_spk
            e_exp = e_spk.unsqueeze(1)  # [B, 1, 256]
            cos_sim = (z_emb * e_exp).sum(dim=-1)  # [B, T]
            elem_prod = z_emb * e_exp  # [B, T, 256]

            # Stage B: target-conditioned verifier GRU (with regularized FiLM + Hadamard interaction)
            ver_in = self.ver_fuse(torch.cat((self.spk_drop(h_enc), elem_prod, cos_sim.unsqueeze(-1)), dim=-1))
            if self.training:
                # Extra isotropic noise ONLY on FiLM's input during training to prevent key memorization
                e_film = e_spk + torch.randn_like(e_spk) * 0.06
                e_film = (e_film / e_film.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)) * has_speaker
            else:
                e_film = e_spk
            (g1, b1), = self.film(e_film, has_speaker)
            ver_mod = ver_in * (1.0 + g1) + b1
            h_ver, s1 = self.spk_gru1(ver_mod, state_spk[1:2].contiguous())
            next_state_spk = torch.cat((s0, s1), dim=0)

            cos_logit = self.cos_scale * cos_sim + self.cos_bias
            head_delta = self.spk_head(torch.cat((h_ver, cos_sim.unsqueeze(-1)), dim=-1)).squeeze(-1)
            logit_spk = cos_logit + head_delta
        else:
            mic_bypass, next_state_cmn = self._compute_mic_bypass(mic_log_power, state_cmn, as_channels=False)
            fused_in = torch.cat((h_mid, projected, mic_bypass), dim=-1) if mic_bypass is not None else torch.cat((h_mid, projected), dim=-1)
            h = self.speaker_fuse(fused_in)

            if self.config.speaker_arch == "arch_a":
                assert self.film is not None and self.spk_gru0 is not None and self.spk_gru1 is not None
                (g0, b0), (g1, b1) = self.film(e_spk, has_speaker)
                h0, s0 = self.spk_gru0(h * (1.0 + g0) + b0, state_spk[0:1].contiguous())
                h_final, s1 = self.spk_gru1(self.spk_drop(h0) * (1.0 + g1) + b1, state_spk[1:2].contiguous())
                next_state_spk = torch.cat((s0, s1), dim=0)
            elif self.config.speaker_arch == "arch_b":
                assert self.film is not None and self.spk_gru0 is not None
                (g0, b0), = self.film(e_spk, has_speaker)
                h_final, next_state_spk = self.spk_gru0(h * (1.0 + g0) + b0, state_spk[0:1].contiguous())
            elif self.config.speaker_arch == "arch_c":
                assert self.film is not None and self.spk_gru0 is not None and self.pool_merge is not None
                (g0, b0), = self.film(e_spk, has_speaker)
                h0, s0 = self.spk_gru0(h * (1.0 + g0) + b0, state_spk[0:1].contiguous())
                h0_drop = self.spk_drop(h0)
                pool_seq, next_pool = _causal_ema_sequence(h0_drop, state_spk[1], self.config.causal_pool_alpha)
                h_final = self.pool_merge(torch.cat((h0_drop, pool_seq), dim=-1))
                next_state_spk = torch.cat((s0, next_pool.unsqueeze(0)), dim=0)
            else:
                h_final = h
                next_state_spk = state_spk

            z_raw = self.emb_proj(h_final)
            z_emb = z_raw / z_raw.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
            cos_sim = (z_emb * e_spk.unsqueeze(1)).sum(dim=-1)
            cos_logit = self.cos_scale * cos_sim + self.cos_bias
            if self.spk_head is not None:
                head_delta = self.spk_head(torch.cat((h_final, cos_sim.unsqueeze(-1)), dim=-1)).squeeze(-1)
                logit_spk = cos_logit + head_delta
            else:
                logit_spk = cos_logit

        p_near = torch.sigmoid(logit_near)
        p_spk = torch.sigmoid(logit_spk)
        p_target = p_near * p_spk * has_speaker

        return SpeakerDtdOutput(
            logit_near=logit_near,
            p_near=p_near,
            logit_spk=logit_spk,
            p_spk=p_spk,
            p_target=p_target,
            z_emb=z_emb,
            cos_sim=cos_sim,
            state_near=next_state_near,
            state_spk=next_state_spk,
            state_cmn=next_state_cmn,
        )

    def complexity(self) -> SpeakerDtdComplexity:
        cfg = self.config
        fps = cfg.sample_rate // cfg.hop_length
        frontend_frame = 2 * (cfg.frequency_bands * 2) * cfg.frame_length
        proj_frame = cfg.frequency_bands * 5 * cfg.projection_size
        gen_gru_frame = 0
        in_sz = cfg.projection_size
        for _ in range(cfg.gru_layers):
            gen_gru_frame += 3 * cfg.hidden_size * (in_sz + cfg.hidden_size)
            in_sz = cfg.hidden_size
        gen_cls_frame = cfg.hidden_size * (cfg.hidden_size // 2) + cfg.hidden_size // 2
        general_neural_frame = proj_frame + gen_gru_frame + gen_cls_frame

        d_spk = cfg.speaker_hidden_size
        if cfg.speaker_arch == "arch_f":
            mel_frame = 4 * (400 * 512 + 256 * 80)
            deecho_frame = 2 * ((cfg.hidden_size + cfg.projection_size + 320) * 192 + 192 * 80)
            res2d_frame = (
                2 * (4 * 32 * 3 * 5 * 40)
                + (32 * 48 * 3 * 3 * 20)
                + 2 * (48 * 48 * 3 * 3 * 20)
                + (48 * 64 * 3 * 3 * 10)
                + 2 * (64 * 64 * 3 * 3 * 10)
                + (64 * 96 * 3 * 3 * 5)
                + 480 * 256
            )
            enc_in = cfg.hidden_size + cfg.projection_size + 256
            spk_frame = (
                deecho_frame
                + res2d_frame
                + enc_in * d_spk
                + 2 * (3 * d_spk * (d_spk + d_spk))
                + (d_spk * 3) * cfg.speaker_embedding_dim
                + (d_spk + cfg.speaker_embedding_dim + 3) * 128
                + 128
            )
            frontend_frame += mel_frame
        elif cfg.speaker_arch == "arch_e_dual":
            mel_frame = 3 * (512 * 512 + 256 * 80)  # post + mic + render Mel
            stem_ch = 7 if cfg.mic_norm_mode == "freq_ema_cmn" else 5
            stem_frame = (
                stem_ch * 32 * 5 * 40
                + 32 * 64 * 3 * 20
                + 2 * (64 * 64 * 3 * 20)
                + 64 * 96 * 3 * 10
                + 960 * 256
            )
            enc_in = cfg.hidden_size + cfg.projection_size + 256
            spk_frame = (
                stem_frame
                + enc_in * d_spk
                + 2 * (3 * d_spk * (d_spk + d_spk))
                + d_spk * cfg.speaker_embedding_dim
                + (d_spk + cfg.speaker_embedding_dim + 3) * 128
                + 128
            )
            frontend_frame += mel_frame
        elif cfg.speaker_arch == "arch_e":
            mel_frame = 2 * (512 * 512 + 256 * 80)  # mic + render Mel
            stem_ch = 4 if cfg.mic_norm_mode == "freq_ema_cmn" else 3
            stem_frame = (
                stem_ch * 32 * 5 * 40
                + 32 * 64 * 3 * 20
                + 2 * (64 * 64 * 3 * 20)
                + 64 * 96 * 3 * 10
                + 960 * 224
            )
            enc_in = cfg.hidden_size + cfg.projection_size + 224
            spk_frame = (
                stem_frame
                + enc_in * d_spk
                + 2 * (3 * d_spk * (d_spk + d_spk))
                + d_spk * cfg.speaker_embedding_dim
                + (d_spk + cfg.speaker_embedding_dim + 3) * 128
                + 128
            )
            frontend_frame += mel_frame
        elif cfg.speaker_arch == "arch_d":
            mel_frame = 512 * 512 + 256 * 80
            stem_ch = 2 if cfg.mic_norm_mode == "freq_ema_cmn" else 1
            stem_frame = (
                stem_ch * 32 * 5 * 40
                + 32 * 48 * 3 * 20
                + 48 * 48 * 3 * 20
                + 48 * 64 * 3 * 10
                + 640 * 192
            )
            enc_in = cfg.hidden_size + cfg.projection_size + 192
            ver_in = d_spk + cfg.speaker_embedding_dim + 1
            spk_frame = (
                stem_frame
                + enc_in * d_spk
                + 3 * d_spk * (d_spk + d_spk)
                + d_spk * cfg.speaker_embedding_dim
                + ver_in * d_spk
                + (cfg.speaker_embedding_dim + 1) * cfg.film_bottleneck
                + cfg.film_bottleneck * (2 * d_spk)
                + 3 * d_spk * (d_spk + d_spk)
                + (d_spk + 1) * (d_spk // 2)
                + (d_spk // 2)
            )
            frontend_frame += mel_frame
        else:
            mic_extra = cfg.frequency_bands if cfg.mic_norm_mode == "freq_cmvn" else (cfg.frequency_bands * 2 if cfg.mic_norm_mode == "freq_ema_cmn" else 0)
            fuse_in = cfg.hidden_size + cfg.projection_size + mic_extra
            spk_frame = fuse_in * d_spk
            if cfg.speaker_arch == "arch_a":
                spk_frame += (cfg.speaker_embedding_dim + 1) * cfg.film_bottleneck + cfg.film_bottleneck * (4 * d_spk)
                spk_frame += 2 * (3 * d_spk * (d_spk + d_spk))
            elif cfg.speaker_arch == "arch_b":
                spk_frame += (cfg.speaker_embedding_dim + 1) * cfg.film_bottleneck + cfg.film_bottleneck * (2 * d_spk)
                spk_frame += 3 * d_spk * (d_spk + d_spk)
            elif cfg.speaker_arch == "arch_c":
                spk_frame += (cfg.speaker_embedding_dim + 1) * cfg.film_bottleneck + cfg.film_bottleneck * (2 * d_spk)
                spk_frame += 3 * d_spk * (d_spk + d_spk) + (2 * d_spk) * d_spk
            spk_frame += d_spk * cfg.speaker_embedding_dim + cfg.speaker_embedding_dim
            if cfg.speaker_arch != "probe_linear":
                spk_frame += (d_spk + 1) * (d_spk // 2) + (d_spk // 2)

        total_p = sum(p.numel() for p in self.parameters())
        train_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return SpeakerDtdComplexity(
            total_parameters=total_p,
            trainable_parameters=train_p,
            frozen_parameters=total_p - train_p,
            frontend_macs_per_second=frontend_frame * fps,
            general_neural_macs_per_second=general_neural_frame * fps,
            speaker_neural_macs_per_second=spk_frame * fps,
            total_macs_per_second=(frontend_frame + general_neural_frame + spk_frame) * fps,
        )


class StreamingSpeakerDtdWrapper(nn.Module):
    """Static 1-frame ONNX export wrapper (6-in/4-out or 7-in/5-out when EMA-CMN is active)."""

    def __init__(self, model: SpeakerConditionedDtd, target_temperature: float = 1.0):
        super().__init__()
        self.model = model
        self.register_buffer("target_temperature", torch.tensor(float(target_temperature), dtype=torch.float32))

    def forward(
        self,
        microphone: torch.Tensor,
        render: torch.Tensor,
        state_near_in: torch.Tensor,
        state_spk_in: torch.Tensor,
        speaker_embedding: torch.Tensor,
        has_speaker: torch.Tensor,
        state_cmn_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        out = self.model(
            microphone=microphone,
            render=render,
            speaker_embedding=speaker_embedding,
            has_speaker=has_speaker,
            state_near=state_near_in,
            state_spk=state_spk_in,
            state_cmn=state_cmn_in,
        )
        p_near = out.p_near.unsqueeze(-1)  # [1, 1, 1]
        p_spk = torch.sigmoid(out.logit_spk / self.target_temperature)
        p_target = (out.p_near * p_spk * has_speaker).unsqueeze(-1)  # [1, 1, 1]
        if self.model.config.uses_cmn_state:
            assert out.state_cmn is not None
            return p_near, p_target, out.state_near, out.state_spk, out.state_cmn
        return p_near, p_target, out.state_near, out.state_spk


class StreamingDualTapSpeakerDtdWrapper(nn.Module):
    """Static 1-frame ONNX Contract v2.1 wrapper (9-in/5-out) for arch_e_dual (CaptureBeforeAec + Render + CaptureAfterAec)."""

    def __init__(self, model: SpeakerConditionedDtd, target_temperature: float = 1.0):
        super().__init__()
        self.model = model
        self.register_buffer("target_temperature", torch.tensor(float(target_temperature), dtype=torch.float32))

    def forward(
        self,
        microphone: torch.Tensor,
        render: torch.Tensor,
        microphone_after_aec: torch.Tensor,
        has_after_aec: torch.Tensor,
        state_near_in: torch.Tensor,
        state_spk_in: torch.Tensor,
        speaker_embedding: torch.Tensor,
        has_speaker: torch.Tensor,
        state_cmn_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.model(
            microphone=microphone,
            render=render,
            speaker_embedding=speaker_embedding,
            has_speaker=has_speaker,
            state_near=state_near_in,
            state_spk=state_spk_in,
            state_cmn=state_cmn_in,
            microphone_after_aec=microphone_after_aec,
            has_after_aec=has_after_aec,
        )
        assert out.state_cmn is not None
        p_near = out.p_near.unsqueeze(-1)  # [1, 1, 1]
        p_spk = torch.sigmoid(out.logit_spk / self.target_temperature)
        p_target = (out.p_near * p_spk * has_speaker).unsqueeze(-1)  # [1, 1, 1]
        return p_near, p_target, out.state_near, out.state_spk, out.state_cmn
