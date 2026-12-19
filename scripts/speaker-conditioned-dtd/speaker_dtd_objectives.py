from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from speaker_dtd_model import SpeakerDtdOutput, _causal_ema_sequence

_NEG_LN2 = -math.log(2.0)


def log1mexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically exact log(1 - exp(x)) for x <= 0 without gradient dead-zones."""
    x_safe = x.clamp_max(-1e-7)
    branch_low = torch.log1p(-torch.exp(x_safe.clamp_max(_NEG_LN2)))
    branch_high = torch.log((-torch.expm1(x_safe.clamp_min(_NEG_LN2))).clamp_min(1e-12))
    return torch.where(x_safe < _NEG_LN2, branch_low, branch_high)


class WeSpeakerCentroidAamSoftmax(nn.Module):
    """Training-only AAM-Softmax over fixed train-split WeSpeaker centroids (ZERO ONNX export overhead).

    Locking class prototypes directly to the train-split WeSpeaker centroids guarantees that 3,737-way
    angular-margin discrimination operates in the exact WeSpeaker hypersphere coordinate system,
    transferring directly to unseen speakers without any rotation gap.
    """

    def __init__(self, train_centroids: np.ndarray | torch.Tensor, scale: float = 24.0, margin: float = 0.20, max_frames: int = 2048):
        super().__init__()
        w = torch.as_tensor(train_centroids, dtype=torch.float32)
        if w.ndim != 2 or w.shape[0] == 0:
            raise ValueError(f"Expected non-empty [N_train, 256] centroids, got {tuple(w.shape)}")
        w = F.normalize(w, p=2, dim=-1, eps=1e-8)
        self.register_buffer("weight", w, persistent=False)
        self.scale = float(scale)
        self.margin = float(margin)
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin
        self.max_frames = int(max_frames)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """embeddings: [N, 256] (L2-normalized), labels: [N] int64 in [0, num_classes)."""
        if embeddings.shape[0] == 0:
            return torch.zeros((), device=embeddings.device, dtype=torch.float32)
        if embeddings.shape[0] > self.max_frames:
            idx = torch.randperm(embeddings.shape[0], device=embeddings.device)[: self.max_frames]
            embeddings = embeddings[idx]
            labels = labels[idx]

        z = F.normalize(embeddings.float(), p=2, dim=-1, eps=1e-6)
        cosine = F.linear(z, self.weight).clamp(-1.0 + 1e-6, 1.0 - 1e-6)  # [M, C]
        row_idx = torch.arange(z.shape[0], device=z.device)
        cos_y = cosine[row_idx, labels]
        sin_y = torch.sqrt((1.0 - cos_y * cos_y).clamp_min(1e-8))
        phi_y = cos_y * self.cos_m - sin_y * self.sin_m
        phi_y = torch.where(cos_y > self.th, phi_y, cos_y - self.mm)

        logits = cosine.clone()
        logits[row_idx, labels] = phi_y
        logits = logits * self.scale
        return F.cross_entropy(logits, labels)


@dataclass(frozen=True)
class SpeakerLossConfig:
    w_spk_cond: float = 1.0
    w_target_log_joint: float = 1.0
    w_target_hn: float = 0.25
    w_short_onset: float = 0.15
    w_emb_win: float = 1.5
    w_aam: float = 0.25
    w_infonce: float = 0.30
    pos_weight_joint: float = 1.3
    short_impostor_boost: float = 1.5
    hn_window_hops: int = 4
    hn_margin: float = 0.10
    onset_window_hops: int = 12  # 240 ms
    emb_pool_alpha: float = 0.065  # ~300 ms causal EMA
    emb_min_onset_hops: int = 3  # >= 60 ms into active speech (covers 200-600ms short words too!)
    infonce_temp: float = 0.08


def _post_onset_mask(y_near: torch.Tensor, min_hops: int) -> torch.Tensor:
    if min_hops <= 1:
        return y_near
    kernel = torch.ones((1, 1, min_hops), device=y_near.device, dtype=y_near.dtype)
    padded = F.pad(y_near.unsqueeze(1), (min_hops - 1, 0))
    with torch.backends.cudnn.flags(enabled=not y_near.is_cuda):
        run_sum = F.conv1d(padded, kernel).squeeze(1)
    return (run_sum >= (min_hops - 0.01)).to(y_near.dtype)


def _in_batch_infonce(
    z_utt: torch.Tensor,
    teacher_utt: torch.Tensor,
    cls_utt: torch.Tensor,
    temp: float,
) -> torch.Tensor:
    """Symmetric in-batch InfoNCE matching utterance-pooled acoustic embeddings against leave-one-out WeSpeaker vectors."""
    k = z_utt.shape[0]
    if k < 4:
        return torch.zeros((), device=z_utt.device, dtype=torch.float32)
    z = F.normalize(z_utt.float(), p=2, dim=-1, eps=1e-6)
    t = F.normalize(teacher_utt.float(), p=2, dim=-1, eps=1e-6)
    sim = (z @ t.T) / float(temp)  # [K, K]
    # Mask off-diagonal collisions where two utterances in the batch happen to be from the same speaker
    same_spk = (cls_utt[:, None] == cls_utt[None, :]) & (cls_utt[:, None] >= 0)
    eye = torch.eye(k, device=z.device, dtype=torch.bool)
    collision_mask = same_spk & (~eye)
    sim_masked = sim.masked_fill(collision_mask, -1e4)
    targets = torch.arange(k, device=z.device)
    loss_zt = F.cross_entropy(sim_masked, targets)
    loss_tz = F.cross_entropy(sim_masked.T, targets)
    return 0.5 * (loss_zt + loss_tz)


def compute_speaker_dtd_losses(
    out: SpeakerDtdOutput,
    batch: dict[str, torch.Tensor],
    cfg: SpeakerLossConfig | None = None,
    *,
    aam_head: WeSpeakerCentroidAamSoftmax | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    c = cfg or SpeakerLossConfig()
    device = out.logit_spk.device
    dtype = out.logit_spk.dtype

    has_spk = batch["has_speaker"].to(device=device, dtype=dtype)  # [B, 1]
    y_near = batch["y_near"].to(device=device, dtype=dtype)  # [B, T]
    y_target = batch["y_target"].to(device=device, dtype=dtype)  # [B, T]
    overlap = batch["overlap_mask"].to(device=device, dtype=dtype)  # [B, T]
    ambig_overlap = batch["ambiguous_overlap_mask"].to(device=device, dtype=dtype)  # [B, T]
    short_onset = batch["short_onset_mask"].to(device=device, dtype=dtype)  # [B, T]
    has_short = batch["has_short"].to(device=device, dtype=dtype).unsqueeze(1)  # [B, 1]
    scenario_id = batch["scenario_id"].to(device=device)  # [B]

    valid_cond = has_spk * (1.0 - ambig_overlap)  # [B, T]

    # 1. Conditional speaker discrimination loss on active near-end frames
    spk_mask = valid_cond * y_near
    is_short_imp = ((scenario_id == 2).to(dtype).unsqueeze(1)) * has_short * (1.0 - y_target)
    spk_weights = spk_mask * (1.0 + (c.short_impostor_boost - 1.0) * is_short_imp)
    bce_spk = F.binary_cross_entropy_with_logits(out.logit_spk, y_target, reduction="none")
    loss_spk_cond = (bce_spk * spk_weights).sum() / spk_weights.sum().clamp_min(1.0)

    # 2. Numerically stable log-space joint target loss (frozen logit_near detached!)
    log_p_near = F.logsigmoid(out.logit_near.detach())
    log_p_spk = F.logsigmoid(out.logit_spk)
    log_p_target = log_p_near + log_p_spk
    log_1m_p_target = log1mexp(log_p_target)

    joint_nll = -c.pos_weight_joint * y_target * log_p_target - (1.0 - y_target) * log_1m_p_target
    joint_weights = valid_cond * (1.0 + (c.short_impostor_boost - 1.0) * is_short_imp)
    loss_target_joint = (joint_nll * joint_weights).sum() / joint_weights.sum().clamp_min(1.0)

    # 3. Bounded smooth hard-negative persistent-peak loss
    neg_mask = valid_cond * (1.0 - y_target)
    p_target_det_near = out.p_near.detach() * out.p_spk * has_spk
    p_neg = p_target_det_near * neg_mask
    if c.hn_window_hops > 1:
        k = torch.ones((1, 1, c.hn_window_hops), device=device, dtype=dtype) / float(c.hn_window_hops)
        padded_p = F.pad(p_neg.unsqueeze(1), (c.hn_window_hops - 1, 0))
        with torch.backends.cudnn.flags(enabled=not p_neg.is_cuda):
            rolling = F.conv1d(padded_p, k).squeeze(1)
    else:
        rolling = p_neg
    excess = F.softplus(8.0 * (rolling - c.hn_margin)) / 8.0
    neg_clip_mask = (has_spk.squeeze(1) > 0.5) & (y_target.sum(dim=1) < 0.5)
    frame_hn = (excess * neg_mask).sum() / neg_mask.sum().clamp_min(1.0)
    if torch.any(neg_clip_mask):
        clip_peaks = rolling[neg_clip_mask].max(dim=1).values
        peak_hn = (clip_peaks * clip_peaks).mean()
    else:
        peak_hn = torch.zeros((), device=device, dtype=dtype)
    loss_target_hn = frame_hn + 0.5 * peak_hn

    # 4. Duration-aware short-utterance onset acceleration (first 240 ms)
    w_len = c.onset_window_hops
    decay_kernel = torch.linspace(1.0, 0.25, w_len, device=device, dtype=dtype).flip(0).view(1, 1, w_len)
    padded_onset = F.pad(short_onset.unsqueeze(1), (w_len - 1, 0))
    with torch.backends.cudnn.flags(enabled=not short_onset.is_cuda):
        onset_w = F.conv1d(padded_onset, decay_kernel).squeeze(1).clamp_max(1.5)
    onset_mask = onset_w * y_target * valid_cond
    if onset_mask.sum() > 0.0:
        loss_short_onset = (-log_p_target * onset_mask).sum() / onset_mask.sum().clamp_min(1.0)
    else:
        loss_short_onset = torch.zeros((), device=device, dtype=dtype)

    # 5. Multi-speaker geometric supervision on condition-free acoustic embeddings (z_emb & causal 300ms z_pool)
    need_geom = (c.w_emb_win > 0.0) or (c.w_aam > 0.0 and aam_head is not None) or (c.w_infonce > 0.0)
    loss_emb_win = torch.zeros((), device=device, dtype=torch.float32)
    loss_aam = torch.zeros((), device=device, dtype=torch.float32)
    loss_infonce = torch.zeros((), device=device, dtype=torch.float32)

    if need_geom:
        t_owner = batch["teacher_target_emb"].to(device=device, dtype=torch.float32)  # [B, 256]
        t_imp = batch["teacher_impostor_emb"].to(device=device, dtype=torch.float32)  # [B, 256]
        t_imp_valid = (t_imp.square().sum(dim=-1, keepdim=True) > 0.1).to(torch.float32)  # [B, 1]

        # Gate causal embedding pools in FP32 so FP16 clamp_min(1e-6) NEVER underflows to 0/0 NaN on silent frames!
        z_emb_f = out.z_emb.float()
        init_zero = torch.zeros((z_emb_f.shape[0], z_emb_f.shape[2]), device=device, dtype=torch.float32)
        gated_z = z_emb_f * out.p_near.detach().unsqueeze(-1).float()
        z_fast, _ = _causal_ema_sequence(gated_z, init_zero, 0.18)
        z_fast = z_fast / z_fast.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
        z_med, _ = _causal_ema_sequence(gated_z, init_zero, 0.06)
        z_med = z_med / z_med.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

        post_onset = _post_onset_mask(y_near, c.emb_min_onset_hops).float()
        # Include ALL non-overlap active near-end frames (both clean AND double-talk!) so encoder learns echo-robust voiceprints!
        base_single = has_spk.float() * y_near.float() * (1.0 - overlap.float()) * post_onset
        y_tgt_f = y_target.float()
        owner_mask = base_single * y_tgt_f
        imp_mask = base_single * (1.0 - y_tgt_f) * t_imp_valid
        emb_mask = owner_mask + imp_mask
        active_teacher = y_tgt_f.unsqueeze(-1) * t_owner.unsqueeze(1) + (1.0 - y_tgt_f.unsqueeze(-1)) * t_imp.unsqueeze(1)

        if c.w_emb_win > 0.0 and emb_mask.sum() > 0.0:
            cos_fast = (z_fast * active_teacher).sum(dim=-1)
            cos_med = (z_med * active_teacher).sum(dim=-1)
            cos_inst = (z_emb_f * active_teacher).sum(dim=-1)
            denom = emb_mask.sum().clamp_min(1.0)
            loss_emb_win = 0.40 * (1.0 - cos_med) + 0.35 * (1.0 - cos_fast) + 0.25 * (1.0 - cos_inst)
            loss_emb_win = (loss_emb_win * emb_mask).sum() / denom

        if c.w_aam > 0.0 and aam_head is not None and "target_train_cls" in batch:
            t_cls = batch["target_train_cls"].to(device=device)  # [B]
            i_cls = batch["impostor_train_cls"].to(device=device)  # [B]
            frame_cls = torch.where(y_target > 0.5, t_cls.unsqueeze(1), i_cls.unsqueeze(1))  # [B, T]
            valid_aam = (emb_mask > 0.5) & (frame_cls >= 0)
            if torch.any(valid_aam):
                labels_flat = frame_cls[valid_aam]
                loss_aam_med = aam_head(z_med[valid_aam], labels_flat)
                loss_aam_fast = aam_head(z_fast[valid_aam], labels_flat)
                loss_aam_inst = aam_head(out.z_emb[valid_aam], labels_flat)
                loss_aam = 0.45 * loss_aam_med + 0.35 * loss_aam_fast + 0.20 * loss_aam_inst

        if c.w_infonce > 0.0:
            # Utterance-level pooling over owner segments and impostor segments in batch
            t_cls = batch.get("target_train_cls", torch.full((out.z_emb.shape[0],), -1, dtype=torch.long)).to(device=device)
            i_cls = batch.get("impostor_train_cls", torch.full((out.z_emb.shape[0],), -1, dtype=torch.long)).to(device=device)
            z_utts: list[torch.Tensor] = []
            t_utts: list[torch.Tensor] = []
            c_utts: list[torch.Tensor] = []
            for seg_mask, seg_teacher, seg_cls in ((owner_mask, t_owner, t_cls), (imp_mask, t_imp, i_cls)):
                cnts = seg_mask.sum(dim=1)  # [B]
                valid_b = cnts >= 3.0
                if torch.any(valid_b):
                    m = seg_mask[valid_b].unsqueeze(-1)  # [K, T, 1]
                    pooled = (out.z_emb[valid_b].float() * m.float()).sum(dim=1) / cnts[valid_b].unsqueeze(-1).float()
                    z_utts.append(pooled)
                    t_utts.append(seg_teacher[valid_b].float())
                    c_utts.append(seg_cls[valid_b])
            if z_utts:
                loss_infonce = _in_batch_infonce(
                    torch.cat(z_utts, dim=0),
                    torch.cat(t_utts, dim=0),
                    torch.cat(c_utts, dim=0),
                    c.infonce_temp,
                )

    total = (
        c.w_spk_cond * loss_spk_cond
        + c.w_target_log_joint * loss_target_joint
        + c.w_target_hn * loss_target_hn
        + c.w_short_onset * loss_short_onset
        + c.w_emb_win * loss_emb_win
        + c.w_aam * loss_aam
        + c.w_infonce * loss_infonce
    )
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_spk_cond": float(loss_spk_cond.detach().item()),
        "loss_target_joint": float(loss_target_joint.detach().item()),
        "loss_target_hn": float(loss_target_hn.detach().item()),
        "loss_short_onset": float(loss_short_onset.detach().item()),
        "loss_emb_win": float(loss_emb_win.detach().item()),
        "loss_aam": float(loss_aam.detach().item()),
        "loss_infonce": float(loss_infonce.detach().item()),
    }
    return total, metrics
