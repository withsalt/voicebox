from __future__ import annotations

import argparse
import ctypes
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from evaluate_speaker_dtd import evaluate_model_on_dataset
from speaker_dtd_dataset import OnlineSpeakerDtdDataset, SpeakerDtdDataset, load_train_speaker_centroids
from speaker_dtd_model import SpeakerConditionedDtd, SpeakerDtdConfig, SpeakerDtdOutput
from speaker_dtd_objectives import SpeakerLossConfig, WeSpeakerCentroidAamSoftmax, compute_speaker_dtd_losses

DEFAULT_CANDIDATE01_CKPT = Path(r"E:\Projects\render-aware-dtd\artifacts-v6\candidate-01\checkpoints\epoch-147.pt")


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_windows_memory_pct() -> dict[str, float]:
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        commit_used = stat.ullTotalPageFile - stat.ullAvailPageFile
        commit_pct = 100.0 * commit_used / max(1, stat.ullTotalPageFile)
        phys_used = stat.ullTotalPhys - stat.ullAvailPhys
        phys_pct = 100.0 * phys_used / max(1, stat.ullTotalPhys)
        return {
            "phys_used_pct": round(phys_pct, 1),
            "commit_used_pct": round(commit_pct, 1),
            "commit_used_gb": round(commit_used / (1024**3), 2),
        }
    except Exception:
        return {"phys_used_pct": -1.0, "commit_used_pct": -1.0, "commit_used_gb": -1.0}


def constraint_first_rank_key(val_report: dict[str, Any], *, max_imp_far: float = 0.12) -> tuple[float, ...]:
    """Lexicographic constraint-first ranking (inheriting select_v5 philosophy, NO mixed scalar masking regressions!)."""
    imp_far = float(val_report["negative_fast_3hop"]["impostor_dt_all"]["clip_far"])
    echo_same_far = float(val_report["negative_fast_3hop"]["pure_echo_same_timbre_target"]["clip_far"])
    echo_std_far = float(val_report["negative_fast_3hop"]["pure_echo_standard_target"]["clip_far"])
    owner_rec_lo95 = float(val_report["positive_fast_3hop"]["owner_dt_all"]["recall_lower95"])
    short_rec_lo95 = float(val_report["positive_fast_3hop"]["owner_dt_short"]["recall_lower95"])
    eer_hard = float(val_report["clip_eer"]["owner_dt_vs_impostor_hard"])
    eer_frame = float(val_report["frame_metrics"]["p_spk_active_frame_eer"])
    p_tgt_ap = float(val_report["frame_metrics"]["p_target_ap"])
    p95_lat = float(val_report["positive_fast_3hop"]["owner_dt_all"]["latency_p95_ms"])
    ece = float(val_report["calibration"]["p_target_ece"])

    passes_far_cap = 1.0 if imp_far <= max_imp_far else 0.0
    passes_echo_cap = 1.0 if echo_same_far <= max(0.05, echo_std_far + 0.04) else 0.0
    # Higher tuple is better:
    # 1) Hard FAR & echo caps
    # 2) Low EER (primary discrimination quality) & high target AP
    # 3) Owner DT & short-word recall lower95
    # 4) Lower P95 latency & ECE
    return (
        passes_far_cap,
        passes_echo_cap,
        round(1.0 - eer_hard, 4),
        round(1.0 - eer_frame, 4),
        round(0.6 * owner_rec_lo95 + 0.4 * short_rec_lo95, 4),
        round(p_tgt_ap, 4),
        round(-p95_lat, 1),
        round(-ece, 4),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train frozen-backbone Speaker-Conditioned Render-Aware DTD.")
    parser.add_argument("--train-manifest", type=Path, default=None, help="Materialized train manifest (optional if --online-synthesis is set)")
    parser.add_argument("--online-synthesis", action="store_true", help="Synthesize fresh non-repeating 8s 4-ch training clips on-the-fly each epoch")
    parser.add_argument("--catalog", type=Path, default=Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\catalog\speaker_catalog.json"))
    parser.add_argument("--v5-manifests", type=Path, default=Path(r"E:\Projects\render-aware-dtd\datasets\render-aware-dtd-v5\manifests"))
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--emb-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--candidate01-ckpt", type=Path, default=DEFAULT_CANDIDATE01_CKPT)
    parser.add_argument("--init-from", type=Path, default=None, help="Optional Stage-A pretrained checkpoint to warm-start speaker branch")
    parser.add_argument("--speaker-arch", choices=["arch_a", "arch_b", "arch_c", "arch_d", "arch_e", "arch_e_dual", "arch_f", "probe_linear"], default="arch_e_dual")
    parser.add_argument("--dual-tap", action="store_true", help="Enable dual-tap AEC synthesis for online training")
    parser.add_argument("--aec-frontend", choices=["linear_pbfdaf", "webrtc_apm"], default="linear_pbfdaf")
    parser.add_argument("--causal-hw-prob", type=float, default=0.78, help="Fraction of online dual-tap far-end clips using causal hardware path")
    parser.add_argument("--mic-norm-mode", choices=["none", "freq_cmvn", "freq_ema_cmn"], default="freq_ema_cmn")
    parser.add_argument("--w-emb-win", type=float, default=1.5)
    parser.add_argument("--w-aam", type=float, default=0.25)
    parser.add_argument("--w-infonce", type=float, default=0.30)
    parser.add_argument("--w-target-hn", type=float, default=0.25)
    parser.add_argument("--w-short-onset", type=float, default=0.15)
    parser.add_argument("--w-deecho", type=float, default=0.50)
    parser.add_argument("--aam-scale", type=float, default=24.0)
    parser.add_argument("--aam-margin", type=float, default=0.20)
    parser.add_argument("--film-bottleneck", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--samples-per-epoch", type=int, default=0, help="0 = use entire train dataset per epoch")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main() -> None:
    # CRITICAL machine constraint: disable cuDNN to avoid CUDA 13.4 / cuDNN 9.28 sublibrary exit crash!
    torch.backends.cudnn.enabled = False
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = SpeakerDtdConfig(
        speaker_arch=args.speaker_arch,
        mic_norm_mode=args.mic_norm_mode,
        film_bottleneck=args.film_bottleneck,
    )
    loss_cfg = SpeakerLossConfig(
        w_emb_win=args.w_emb_win,
        w_aam=args.w_aam,
        w_infonce=args.w_infonce,
        w_target_hn=args.w_target_hn,
        w_short_onset=args.w_short_onset,
    )
    model = SpeakerConditionedDtd(model_cfg)
    backbone_info = model.load_frozen_backbone(args.candidate01_ckpt)
    if args.init_from is not None:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(init_ckpt["model_state"], strict=False)
        # Re-assert frozen candidate-01 backbone weights remain 100% untouched & frozen!
        backbone_info = model.load_frozen_backbone(args.candidate01_ckpt)
        print(f"[init_from] Loaded Stage-A weights from {args.init_from} (missing={len(missing)}, unexpected={len(unexpected)})", flush=True)
    model.to(device)

    train_centroids, train_cls_map = load_train_speaker_centroids(args.emb_dir)
    aam_head: WeSpeakerCentroidAamSoftmax | None = None
    if args.w_aam > 0.0 and train_centroids.shape[0] > 0:
        aam_head = WeSpeakerCentroidAamSoftmax(
            train_centroids,
            scale=args.aam_scale,
            margin=args.aam_margin,
        ).to(device)

    # Hard assertion: zero trainable params in frozen backbone!
    frozen_trainable = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    assert frozen_trainable == 0, f"Backbone must be permanently frozen, found {frozen_trainable} trainable params!"

    complexity = model.complexity()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    use_amp = (device.type == "cuda") and (not args.no_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if args.online_synthesis:
        n_online = args.samples_per_epoch if args.samples_per_epoch > 0 else 12000
        train_ds: SpeakerDtdDataset | OnlineSpeakerDtdDataset = OnlineSpeakerDtdDataset(
            args.catalog,
            args.emb_dir,
            args.v5_manifests,
            samples_per_epoch=n_online,
            seed=args.seed,
            train_cls_map=train_cls_map,
            dual_tap=(args.dual_tap or model_cfg.uses_dual_tap),
            causal_hw_prob=args.causal_hw_prob,
            aec_frontend=args.aec_frontend,
        )
    else:
        if args.train_manifest is None:
            raise ValueError("Provide --train-manifest or set --online-synthesis")
        train_ds = SpeakerDtdDataset(args.train_manifest, args.emb_dir, is_train=True, seed=args.seed, train_cls_map=train_cls_map)
    val_ds = SpeakerDtdDataset(args.val_manifest, args.emb_dir, is_train=False, seed=args.seed + 777)

    history: list[dict[str, Any]] = []
    best_rank: tuple[float, ...] | None = None
    best_epoch = -1
    best_val_report: dict[str, Any] | None = None
    no_improve = 0

    print(
        json.dumps(
            {
                "run": str(args.out_dir),
                "device": str(device),
                "cudnn_enabled": torch.backends.cudnn.enabled,
                "amp": use_amp,
                "arch": args.speaker_arch,
                "mic_norm": args.mic_norm_mode,
                "w_emb_win": args.w_emb_win,
                "w_aam": args.w_aam,
                "w_infonce": args.w_infonce,
                "aam_train_speakers": int(train_centroids.shape[0]),
                "trainable_params": complexity.trainable_parameters,
                "frozen_params": complexity.frozen_parameters,
                "total_mmacs_per_sec": round(complexity.total_macs_per_second / 1e6, 2),
                "train_clips": len(train_ds),
                "val_clips": len(val_ds),
                "backbone_info": backbone_info,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        train_ds.set_epoch(epoch)

        # Cosine schedule with linear warmup
        if epoch <= args.warmup_epochs:
            lr_now = args.lr * (epoch / float(max(1, args.warmup_epochs)))
        else:
            prog = (epoch - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        if args.samples_per_epoch > 0 and args.samples_per_epoch < len(train_ds):
            rng_ep = np.random.default_rng(args.seed + epoch * 10007)
            sub_idx = rng_ep.choice(len(train_ds), size=args.samples_per_epoch, replace=False).tolist()
            epoch_ds = Subset(train_ds, sub_idx)
        else:
            epoch_ds = train_ds

        loader = DataLoader(
            epoch_ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            persistent_workers=False,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )

        model.train(True)
        assert not model.backbone.training, "Frozen backbone accidentally switched to train()!"
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        loss_accum: dict[str, float] = {}
        grad_norms: list[float] = []
        steps = 0

        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            mic = batch["microphone"].to(device, non_blocking=True)
            ren = batch["render"].to(device, non_blocking=True)
            emb = batch["speaker_embedding"].to(device, non_blocking=True)
            has_spk = batch["has_speaker"].to(device, non_blocking=True)
            mic_after = batch["microphone_after_aec"].to(device, non_blocking=True) if "microphone_after_aec" in batch else None
            has_aec = batch["has_after_aec"].to(device, non_blocking=True) if "has_after_aec" in batch else None

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                if model_cfg.speaker_arch in ("arch_e", "arch_e_dual", "arch_f"):
                    if model_cfg.speaker_arch == "arch_f":
                        logit_near, h_enc, z_emb, z_fast, z_med, _, clean_mel_hat, s_near, s_spk, s_cmn = model.encode_arch_f(mic, ren)
                    elif model_cfg.speaker_arch == "arch_e_dual":
                        logit_near, h_enc, z_emb, z_fast, z_med, _, s_near, s_spk, s_cmn = model.encode_arch_e_dual(
                            mic, ren, microphone_after_aec=mic_after, has_after_aec=has_aec
                        )
                        clean_mel_hat = None
                    else:
                        logit_near, h_enc, z_emb, z_fast, z_med, _, s_near, s_spk, s_cmn = model.encode_arch_e(mic, ren)
                        clean_mel_hat = None
                    logit_spk, cos_sim = model.score_arch_e_head(h_enc, z_emb, z_fast, z_med, emb, has_spk)
                    p_near = torch.sigmoid(logit_near)
                    p_spk = torch.sigmoid(logit_spk)
                    out = SpeakerDtdOutput(
                        logit_near=logit_near,
                        p_near=p_near,
                        logit_spk=logit_spk,
                        p_spk=p_spk,
                        p_target=p_near * p_spk * has_spk,
                        z_emb=z_emb,
                        cos_sim=cos_sim,
                        state_near=s_near,
                        state_spk=s_spk,
                        state_cmn=s_cmn,
                        clean_mel_hat=clean_mel_hat,
                    )
                    loss, l_metrics = compute_speaker_dtd_losses(out, batch, loss_cfg, aam_head=aam_head)

                    # 80-bin supervised spectral de-echo loss on active near-end frames (arch_f)
                    if clean_mel_hat is not None and args.w_deecho > 0.0 and "prop_nearend" in batch and model.mel10_frontend is not None:
                        prop_near = batch["prop_nearend"].to(device, non_blocking=True)
                        tgt_mel = model.mel10_frontend(prop_near).detach()
                        y_n_2 = batch["y_near"].to(device, non_blocking=True).repeat_interleave(2, dim=1)
                        denom_de = (y_n_2.sum() * float(clean_mel_hat.shape[-1])).clamp_min(1.0)
                        hat_f = clean_mel_hat.float()
                        tgt_f = tgt_mel.float()
                        l_de_raw = (F.smooth_l1_loss(hat_f, tgt_f, reduction="none") * y_n_2.unsqueeze(-1)).sum() / denom_de
                        hm = hat_f.mean(dim=-1, keepdim=True); hs = torch.sqrt((hat_f - hm).square().mean(dim=-1, keepdim=True) + 1e-5)
                        tm = tgt_f.mean(dim=-1, keepdim=True); ts = torch.sqrt((tgt_f - tm).square().mean(dim=-1, keepdim=True) + 1e-5)
                        l_de_sh = (F.smooth_l1_loss((hat_f - hm) / hs, (tgt_f - tm) / ts, reduction="none") * y_n_2.unsqueeze(-1)).sum() / denom_de
                        loss_deecho = l_de_raw + 0.7 * l_de_sh
                        loss = loss + args.w_deecho * loss_deecho
                        l_metrics["loss_deecho"] = float(loss_deecho.detach().item())

                    # Zero-cost multi-pair verification on arch_e (reuses condition-free encoder output!)
                    aux_cfg = SpeakerLossConfig(
                        w_spk_cond=1.0,
                        w_target_log_joint=1.0,
                        w_target_hn=loss_cfg.w_target_hn,
                        w_short_onset=0.0,
                        w_emb_win=0.0,
                        w_aam=0.0,
                        w_infonce=0.0,
                    )
                    t_cls = batch["target_train_cls"].to(device, non_blocking=True)
                    i_cls = batch["impostor_train_cls"].to(device, non_blocking=True)
                    roll_emb = torch.roll(emb, shifts=1, dims=0)
                    roll_cls = torch.roll(t_cls, shifts=1, dims=0)
                    roll_has = (
                        (has_spk.squeeze(1) > 0.5)
                        & (torch.roll(has_spk.squeeze(1), shifts=1, dims=0) > 0.5)
                        & (roll_cls >= 0)
                        & (roll_cls != t_cls)
                        & (roll_cls != i_cls)
                    ).float().unsqueeze(1)
                    if torch.any(roll_has > 0.5):
                        l_neg, c_neg = model.score_arch_e_head(h_enc, z_emb, z_fast, z_med, roll_emb, roll_has)
                        p_neg = torch.sigmoid(l_neg)
                        out_neg = SpeakerDtdOutput(
                            logit_near=logit_near, p_near=p_near, logit_spk=l_neg, p_spk=p_neg,
                            p_target=p_near * p_neg * roll_has, z_emb=z_emb, cos_sim=c_neg,
                            state_near=s_near, state_spk=s_spk, state_cmn=s_cmn,
                        )
                        batch_neg = {
                            **batch,
                            "has_speaker": roll_has,
                            "y_target": torch.zeros_like(batch["y_target"]),
                        }
                        loss_aux_neg, _ = compute_speaker_dtd_losses(out_neg, batch_neg, aux_cfg, aam_head=None)
                        loss = loss + 0.15 * loss_aux_neg

                    # Mirror-positive pass: score impostor speech against impostor's own embedding (doubles positive DT!)
                    t_imp_emb = batch["teacher_impostor_emb"].to(device, non_blocking=True)
                    imp_valid = (
                        (has_spk.squeeze(1) > 0.5)
                        & (t_imp_emb.square().sum(dim=-1) > 0.1)
                        & (batch["overlap_mask"].to(device, non_blocking=True).sum(dim=1) < 0.5)
                    ).float().unsqueeze(1)
                    if torch.any(imp_valid > 0.5):
                        imp_e_jit = t_imp_emb + torch.randn_like(t_imp_emb) * 0.03
                        imp_e_jit = imp_e_jit / imp_e_jit.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
                        l_pos, c_pos = model.score_arch_e_head(h_enc, z_emb, z_fast, z_med, imp_e_jit, imp_valid)
                        p_pos = torch.sigmoid(l_pos)
                        out_pos = SpeakerDtdOutput(
                            logit_near=logit_near, p_near=p_near, logit_spk=l_pos, p_spk=p_pos,
                            p_target=p_near * p_pos * imp_valid, z_emb=z_emb, cos_sim=c_pos,
                            state_near=s_near, state_spk=s_spk, state_cmn=s_cmn,
                        )
                        y_imp_tgt = (batch["y_near"] * (1.0 - batch["y_target"])).clamp(0.0, 1.0)
                        batch_pos = {
                            **batch,
                            "has_speaker": imp_valid,
                            "y_target": y_imp_tgt,
                        }
                        loss_aux_pos, _ = compute_speaker_dtd_losses(out_pos, batch_pos, aux_cfg, aam_head=None)
                        loss = loss + 0.25 * loss_aux_pos
                else:
                    out = model(mic, ren, emb, has_spk)
                    loss, l_metrics = compute_speaker_dtd_losses(out, batch, loss_cfg, aam_head=aam_head)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=3.0).item())
            scaler.step(optimizer)
            scaler.update()

            grad_norms.append(gnorm)
            for k, v in l_metrics.items():
                loss_accum[k] = loss_accum.get(k, 0.0) + v
            steps += 1

        train_sec = time.perf_counter() - t_ep
        avg_losses = {k: round(v / max(1, steps), 4) for k, v in loss_accum.items()}
        peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0
        mem_stat = get_windows_memory_pct()

        t_val = time.perf_counter()
        val_report = evaluate_model_on_dataset(
            model, val_ds, device, batch_size=args.batch_size, num_workers=min(2, args.num_workers)
        )
        val_sec = time.perf_counter() - t_val
        rank_key = constraint_first_rank_key(val_report)

        improved = best_rank is None or rank_key > best_rank
        if improved:
            best_rank = rank_key
            best_epoch = epoch
            best_val_report = val_report
            no_improve = 0
            ckpt_payload = {
                "format_version": 2,
                "epoch": epoch,
                "model_config": model_cfg.to_dict(),
                "loss_config": loss_cfg.__dict__,
                "model_state": model.state_dict(),
                "decision_threshold": float(backbone_info.get("decision_threshold") or 0.55),
                "target_decision_threshold": val_report["operating_threshold"],
                "target_temperature": val_report["calibrated_temperature"],
                "validation_report": val_report,
                "rank_key": list(rank_key),
            }
            torch.save(ckpt_payload, args.out_dir / "best.pt")
        else:
            no_improve += 1

        ep_rec = {
            "epoch": epoch,
            "lr": round(lr_now, 6),
            "steps": steps,
            "train_sec": round(train_sec, 2),
            "sec_per_step": round(train_sec / max(1, steps), 3),
            "val_sec": round(val_sec, 2),
            "peak_vram_mb": peak_vram_mb,
            "mem": mem_stat,
            "grad_norm_mean": round(float(np.mean(grad_norms)) if grad_norms else 0.0, 3),
            "train_losses": avg_losses,
            "val_summary": {
                "thr": val_report["operating_threshold"],
                "temp": val_report["calibrated_temperature"],
                "frame_spk_eer": val_report["frame_metrics"]["p_spk_active_frame_eer"],
                "frame_cos_eer": val_report["frame_metrics"]["p_spk_cos_frame_eer"],
                "st_eer": val_report["frame_metrics"]["single_talk_frame_eer"],
                "dt_eer": val_report["frame_metrics"]["double_talk_frame_eer"],
                "p_tgt_ap": val_report["frame_metrics"]["p_target_ap"],
                "clip_eer_all": val_report["clip_eer"]["owner_dt_vs_impostor_all"],
                "clip_eer_hard": val_report["clip_eer"]["owner_dt_vs_impostor_hard"],
                "owner_dt_rec": val_report["positive_fast_3hop"]["owner_dt_all"]["recall"],
                "owner_dt_p50_ms": val_report["positive_fast_3hop"]["owner_dt_all"]["latency_p50_ms"],
                "short_dt_rec": val_report["positive_fast_3hop"]["owner_dt_short"]["recall"],
                "same_timbre_dt_rec": val_report["positive_fast_3hop"]["same_timbre_owner_dt"]["recall"],
                "imp_dt_far": val_report["negative_fast_3hop"]["impostor_dt_all"]["clip_far"],
                "imp_hard_far": val_report["negative_fast_3hop"]["impostor_dt_hard"]["clip_far"],
                "echo_same_far": val_report["negative_fast_3hop"]["pure_echo_same_timbre_target"]["clip_far"],
                "noise_far": val_report["negative_fast_3hop"]["pure_noise_target"]["clip_far"],
                "ece": val_report["calibration"]["p_target_ece"],
            },
            "improved": improved,
        }
        history.append(ep_rec)
        vs = ep_rec["val_summary"]
        print(
            f"[ep {epoch:03d}] {ep_rec['train_sec']:.1f}s ({ep_rec['sec_per_step']:.3f}s/st) "
            f"vram={peak_vram_mb:.0f}MB commit={mem_stat['commit_used_pct']}% "
            f"loss={avg_losses['loss_total']:.3f}(aam={avg_losses['loss_aam']:.2f},emb={avg_losses['loss_emb_win']:.2f},nce={avg_losses['loss_infonce']:.2f}) | "
            f"fEER={vs['frame_spk_eer']:.4f} cosEER={vs['frame_cos_eer']:.4f} ST={vs['st_eer']:.4f} DT={vs['dt_eer']:.4f} "
            f"cEER={vs['clip_eer_all']:.4f}/{vs['clip_eer_hard']:.4f} "
            f"ownRec={vs['owner_dt_rec']:.3f} shRec={vs['short_dt_rec']:.3f} "
            f"impFAR={vs['imp_dt_far']:.3f} p50={vs['owner_dt_p50_ms']:.0f}ms "
            f"{'*BEST*' if improved else ''}",
            flush=True,
        )

        if no_improve >= args.patience:
            print(f"[early_stop] No improvement for {args.patience} epochs (best={best_epoch})", flush=True)
            break

    (args.out_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    if best_val_report is not None:
        (args.out_dir / "validation_report.json").write_text(
            json.dumps(
                {
                    "best_epoch": best_epoch,
                    "model_config": model_cfg.to_dict(),
                    "loss_config": loss_cfg.__dict__,
                    "complexity": complexity.__dict__,
                    "validation_report": best_val_report,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
