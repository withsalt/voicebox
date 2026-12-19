from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from acoustic_synthesis import NUM_FRAMES
from speaker_dtd_dataset import SpeakerDtdDataset
from speaker_dtd_model import SpeakerConditionedDtd


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if total <= 0:
        return 0.0, 0.0, 1.0
    p = successes / float(total)
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def poisson_upper95(count: int, exposure_hours: float) -> tuple[float, float]:
    """Rate per hour and exact-ish Byar/Chi2 95% upper bound."""
    if exposure_hours <= 0.0:
        return 0.0, 0.0
    rate = count / exposure_hours
    # Exact chi-square 95% upper for count k: 0.5 * chi2.ppf(0.95, 2*(k+1))
    # Accurate closed-form Wilson-Hilferty approximation (and exact for k=0: -ln(0.05) = 2.9957)
    if count == 0:
        upper_count = 2.995732273553991
    else:
        df = 2.0 * (count + 1)
        z = 1.6448536269514722  # 95% one-sided
        term = 1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))
        upper_count = 0.5 * df * (term ** 3)
    return rate, upper_count / exposure_hours


def smooth_causal(probs: np.ndarray, hops: int = 3) -> np.ndarray:
    if hops <= 1:
        return probs.copy()
    kernel = np.ones(hops, dtype=np.float64) / float(hops)
    padded = np.pad(probs.astype(np.float64), (hops - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32)


def production_trigger_mask(
    probs: np.ndarray,
    threshold: float,
    *,
    smoothing_hops: int = 3,
    evidence_window_hops: int = 18,
    required_evidence_hops: int = 9,
    tail_hops: int = 4,
) -> np.ndarray:
    """Matches scripts/render-aware-dtd/dtd_event_metrics.py production_trigger_mask."""
    sm = smooth_causal(probs, smoothing_hops)
    acc = (sm >= threshold).astype(np.int32)
    n = acc.shape[0]
    trig = np.zeros(n, dtype=bool)
    win_sum = 0
    tail_sum = 0
    req_tail = math.ceil(tail_hops * 0.5)
    for t in range(n):
        win_sum += int(acc[t])
        if t >= evidence_window_hops:
            win_sum -= int(acc[t - evidence_window_hops])
        tail_sum += int(acc[t])
        if t >= tail_hops:
            tail_sum -= int(acc[t - tail_hops])
        if win_sum >= required_evidence_hops and tail_sum >= req_tail:
            trig[t] = True
    return trig


def fast_short_trigger_mask(probs: np.ndarray, threshold: float, *, smoothing_hops: int = 3, sustain_hops: int = 3) -> np.ndarray:
    """Fast 3-hop smoothed onset trigger suitable for 200-600ms short utterances & soft-ducking."""
    sm = smooth_causal(probs, smoothing_hops)
    acc = (sm >= threshold).astype(np.int32)
    n = acc.shape[0]
    trig = np.zeros(n, dtype=bool)
    run = 0
    for t in range(n):
        run = run + 1 if acc[t] else 0
        if run >= sustain_hops:
            trig[t] = True
    return trig


def extract_true_spans(binary_mask: np.ndarray) -> list[tuple[int, int]]:
    arr = np.asarray(binary_mask > 0.5, dtype=bool)
    if not np.any(arr):
        return []
    padded = np.concatenate(([False], arr, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    stops = np.flatnonzero(diff == -1)
    return [(int(s), int(e)) for s, e in zip(starts, stops)]


def compute_binary_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = (y_true > 0.5).astype(np.int32)
    pos = int(y.sum())
    if pos == 0 or pos == y.size:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, y.size + 1, dtype=np.float64)
    prec = tp / ranks
    return float(np.sum(prec[y_sorted == 1]) / pos)


def compute_eer(pos_scores: np.ndarray, neg_scores: np.ndarray) -> tuple[float, float]:
    """Compute Equal Error Rate (EER) and threshold given positive & negative score arrays."""
    if pos_scores.size == 0 or neg_scores.size == 0:
        return 1.0, 0.5
    scores = np.concatenate([pos_scores, neg_scores]).astype(np.float64)
    labels = np.concatenate([np.ones(pos_scores.size, dtype=np.int32), np.zeros(neg_scores.size, dtype=np.int32)])
    order = np.argsort(-scores, kind="mergesort")
    scores = scores[order]
    labels = labels[order]

    tps = np.cumsum(labels)
    fps = np.cumsum(1 - labels)
    tpr = tps / float(pos_scores.size)
    fpr = fps / float(neg_scores.size)
    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = 0.5 * float(fpr[idx] + fnr[idx])
    return eer, float(scores[idx])


def compute_ece_brier(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> tuple[float, float]:
    if y_true.size == 0:
        return 0.0, 0.0
    y = (y_true > 0.5).astype(np.float64)
    p = np.clip(probs.astype(np.float64), 0.0, 1.0)
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y.size)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(p[mask].mean()) - float(y[mask].mean()))
    return ece, brier


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Grid-search + refine scalar temperature minimizing validation NLL on active near-end frames."""
    if logits.size < 100:
        return 1.0
    y = (labels > 0.5).astype(np.float64)
    z = logits.astype(np.float64)
    best_t = 1.0
    best_nll = float("inf")
    for t in np.concatenate([np.linspace(0.4, 2.5, 43), np.linspace(2.6, 5.0, 13)]):
        zt = z / t
        nll = float(np.mean(np.logaddexp(0.0, zt) - y * zt))
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def _eval_positive_events(
    records: list[dict[str, Any]],
    threshold: float,
    *,
    mode: str = "fast",
    prob_key: str = "p_target",
) -> dict[str, Any]:
    total_events = 0
    detected = 0
    latencies_ms: list[float] = []
    early_triggers = 0
    for rec in records:
        spans = extract_true_spans(rec["y_target"])
        if not spans:
            continue
        trig = (
            fast_short_trigger_mask(rec[prob_key], threshold)
            if mode == "fast"
            else production_trigger_mask(rec[prob_key], threshold)
        )
        # Early trigger check: any trigger strictly before the first positive span (with 2-hop tolerance)
        first_onset = spans[0][0]
        if first_onset > 2 and np.any(trig[: first_onset - 2]):
            early_triggers += 1
        for s, e in spans:
            total_events += 1
            # Allow up to 8 hops (160 ms) trailing hangover after short utterance offset for causal smoothing
            win_end = min(len(trig), e + 8)
            hits = np.flatnonzero(trig[s:win_end])
            if hits.size > 0:
                detected += 1
                latencies_ms.append(float(hits[0]) * 20.0)
    recall, lo95, hi95 = wilson_ci(detected, total_events)
    if latencies_ms:
        lat = np.array(latencies_ms, dtype=np.float64)
        p50, p90, p95, p99 = [float(np.percentile(lat, q)) for q in (50, 90, 95, 99)]
    else:
        p50 = p90 = p95 = p99 = 9999.0
    return {
        "events": total_events,
        "detected": detected,
        "censored": total_events - detected,
        "recall": round(recall, 4),
        "recall_lower95": round(lo95, 4),
        "recall_upper95": round(hi95, 4),
        "early_triggers": early_triggers,
        "latency_p50_ms": round(p50, 1),
        "latency_p90_ms": round(p90, 1),
        "latency_p95_ms": round(p95, 1),
        "latency_p99_ms": round(p99, 1),
    }


def _eval_negative_clips(
    records: list[dict[str, Any]],
    threshold: float,
    *,
    mode: str = "fast",
    prob_key: str = "p_target",
) -> dict[str, Any]:
    clips = len(records)
    triggered_clips = 0
    total_events = 0
    exposure_hours = clips * 8.0 / 3600.0
    for rec in records:
        trig = (
            fast_short_trigger_mask(rec[prob_key], threshold)
            if mode == "fast"
            else production_trigger_mask(rec[prob_key], threshold)
        )
        spans = extract_true_spans(trig)
        if spans:
            triggered_clips += 1
            total_events += len(spans)
    clip_far, lo95, hi95 = wilson_ci(triggered_clips, clips)
    rate_h, upper95_h = poisson_upper95(total_events, exposure_hours)
    return {
        "clips": clips,
        "exposure_hours": round(exposure_hours, 4),
        "triggered_clips": triggered_clips,
        "clip_far": round(clip_far, 4),
        "clip_far_upper95": round(hi95, 4),
        "false_events": total_events,
        "false_events_per_hour": round(rate_h, 2),
        "false_events_per_hour_upper95": round(upper95_h, 2),
    }


def calibrate_threshold_on_records(
    records: list[dict[str, Any]],
    *,
    max_impostor_clip_far: float = 0.08,
    mode: str = "fast",
) -> float:
    """Select fixed target operating threshold on validation maximizing Owner DT Recall under Impostor FAR cap."""
    owner_dt = [r for r in records if r["scenario"] in ("owner_dt", "same_timbre_owner_dt")]
    imp_dt = [r for r in records if r["scenario"] == "impostor_dt"]
    best_thr = 0.50
    best_recall = -1.0
    fallback_thr = 0.50
    fallback_score = -1e9

    for thr in np.linspace(0.20, 0.85, 27):
        t = float(round(thr, 3))
        pos_m = _eval_positive_events(owner_dt, t, mode=mode, prob_key="p_target_cal")
        neg_m = _eval_negative_clips(imp_dt, t, mode=mode, prob_key="p_target_cal")
        score = pos_m["recall"] - 2.0 * neg_m["clip_far"]
        if score > fallback_score:
            fallback_score = score
            fallback_thr = t
        if neg_m["clip_far"] <= max_impostor_clip_far and pos_m["recall"] > best_recall:
            best_recall = pos_m["recall"]
            best_thr = t
    return best_thr if best_recall >= 0.0 else fallback_thr


@torch.no_grad()
def evaluate_model_on_dataset(
    model: SpeakerConditionedDtd,
    dataset: SpeakerDtdDataset,
    device: torch.device,
    *,
    batch_size: int = 64,
    num_workers: int = 2,
    fixed_threshold: float | None = None,
    fixed_temperature: float | None = None,
    force_no_aec: bool = False,
) -> dict[str, Any]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=False,
        pin_memory=(device.type == "cuda"),
    )

    records: list[dict[str, Any]] = []
    # Buffers for frame-level AP, EER, temperature & ECE
    all_spk_logits: list[np.ndarray] = []
    all_spk_cos: list[np.ndarray] = []
    all_spk_labels: list[np.ndarray] = []
    st_spk_logits: list[np.ndarray] = []
    st_spk_labels: list[np.ndarray] = []
    dt_spk_logits: list[np.ndarray] = []
    dt_spk_labels: list[np.ndarray] = []
    all_tgt_probs: list[np.ndarray] = []
    all_tgt_labels: list[np.ndarray] = []
    all_near_probs: list[np.ndarray] = []
    all_near_labels: list[np.ndarray] = []

    clip_pos_scores_dt: list[float] = []
    clip_neg_scores_imp_all: list[float] = []
    clip_neg_scores_imp_hard: list[float] = []
    clip_neg_scores_imp_rand: list[float] = []

    row_cursor = 0
    for batch in loader:
        bsz = batch["microphone"].shape[0]
        mic_t = batch["microphone"].to(device, non_blocking=True)
        ren_t = batch["render"].to(device, non_blocking=True)
        if model.config.uses_dual_tap:
            if force_no_aec:
                post_t = torch.zeros_like(mic_t)
                has_aec_t = torch.zeros((bsz, 1), device=device, dtype=mic_t.dtype)
            else:
                post_t = batch["microphone_after_aec"].to(device, non_blocking=True)
                has_aec_t = batch["has_after_aec"].to(device, non_blocking=True)
            out = model(
                microphone=mic_t,
                render=ren_t,
                speaker_embedding=batch["speaker_embedding"].to(device, non_blocking=True),
                has_speaker=batch["has_speaker"].to(device, non_blocking=True),
                microphone_after_aec=post_t,
                has_after_aec=has_aec_t,
            )
        else:
            out = model(
                microphone=mic_t,
                render=ren_t,
                speaker_embedding=batch["speaker_embedding"].to(device, non_blocking=True),
                has_speaker=batch["has_speaker"].to(device, non_blocking=True),
            )
        p_near_np = out.p_near.cpu().numpy()
        logit_spk_np = out.logit_spk.cpu().numpy()
        cos_sim_np = out.cos_sim.cpu().numpy()
        p_spk_np = out.p_spk.cpu().numpy()
        p_target_np = out.p_target.cpu().numpy()
        y_near_np = batch["y_near"].numpy()
        y_target_np = batch["y_target"].numpy()
        ambig_np = batch["ambiguous_overlap_mask"].numpy()
        has_spk_np = batch["has_speaker"].numpy().reshape(-1)

        for i in range(bsz):
            row = dataset.rows[row_cursor]
            row_cursor += 1
            rec = {
                "scenario": row["scenario"],
                "sub_scenario": row.get("sub_scenario", row["scenario"]),
                "impostor_kind": row.get("impostor_kind", ""),
                "has_short": bool(row.get("has_short_utterance", False)),
                "ser_db": float(row.get("ser_db", 0.0)),
                "has_speaker": float(has_spk_np[i]),
                "p_near": p_near_np[i],
                "logit_spk": logit_spk_np[i],
                "p_spk": p_spk_np[i],
                "p_target": p_target_np[i],
                "y_near": y_near_np[i],
                "y_target": y_target_np[i],
            }
            records.append(rec)

            valid = (ambig_np[i] < 0.5)
            all_near_probs.append(p_near_np[i][valid])
            all_near_labels.append(y_near_np[i][valid])

            if has_spk_np[i] > 0.5:
                all_tgt_probs.append(p_target_np[i][valid])
                all_tgt_labels.append(y_target_np[i][valid])
                act_near = valid & (y_near_np[i] > 0.5)
                if np.any(act_near):
                    all_spk_logits.append(logit_spk_np[i][act_near])
                    all_spk_cos.append(cos_sim_np[i][act_near])
                    all_spk_labels.append(y_target_np[i][act_near])
                    if row["scenario"] == "single_talk":
                        st_spk_logits.append(logit_spk_np[i][act_near])
                        st_spk_labels.append(y_target_np[i][act_near])
                    elif row["scenario"] in ("owner_dt", "same_timbre_owner_dt", "impostor_dt"):
                        dt_spk_logits.append(logit_spk_np[i][act_near])
                        dt_spk_labels.append(y_target_np[i][act_near])

                # Clip-level 3-hop smoothed peak score for DT EER
                sm_peak = float(np.max(smooth_causal(p_target_np[i], 3)))
                if row["scenario"] in ("owner_dt", "same_timbre_owner_dt"):
                    clip_pos_scores_dt.append(sm_peak)
                elif row["scenario"] == "impostor_dt":
                    clip_neg_scores_imp_all.append(sm_peak)
                    if "hard" in rec["impostor_kind"] or "partner" in rec["impostor_kind"] or "same_short" in rec["impostor_kind"]:
                        clip_neg_scores_imp_hard.append(sm_peak)
                    else:
                        clip_neg_scores_imp_rand.append(sm_peak)

    spk_logits_cat = np.concatenate(all_spk_logits) if all_spk_logits else np.zeros(0, dtype=np.float32)
    spk_cos_cat = np.concatenate(all_spk_cos) if all_spk_cos else np.zeros(0, dtype=np.float32)
    spk_labels_cat = np.concatenate(all_spk_labels) if all_spk_labels else np.zeros(0, dtype=np.float32)
    temperature = fixed_temperature if fixed_temperature is not None else fit_temperature(spk_logits_cat, spk_labels_cat)

    # Apply calibrated temperature to p_spk & p_target if != 1.0
    if abs(temperature - 1.0) > 1e-4:
        for rec in records:
            if rec["has_speaker"] > 0.5:
                ps = 1.0 / (1.0 + np.exp(-np.clip(rec["logit_spk"] / temperature, -40.0, 40.0)))
                rec["p_spk_cal"] = ps.astype(np.float32)
                rec["p_target_cal"] = (rec["p_near"] * ps).astype(np.float32)
            else:
                rec["p_spk_cal"] = rec["p_spk"]
                rec["p_target_cal"] = rec["p_target"]
    else:
        for rec in records:
            rec["p_spk_cal"] = rec["p_spk"]
            rec["p_target_cal"] = rec["p_target"]

    # Threshold calibration (strictly on validation when fixed_threshold is None)
    thr_fast = fixed_threshold if fixed_threshold is not None else calibrate_threshold_on_records(records, max_impostor_clip_far=0.08, mode="fast")

    # Bucket slices
    owner_dt_all = [r for r in records if r["scenario"] in ("owner_dt", "same_timbre_owner_dt")]
    owner_dt_std = [r for r in records if r["scenario"] == "owner_dt"]
    owner_dt_short = [r for r in owner_dt_std if r["has_short"]]
    owner_dt_normal = [r for r in owner_dt_std if not r["has_short"]]
    same_timbre_pos = [r for r in records if r["scenario"] == "same_timbre_owner_dt"]
    single_owner = [r for r in records if r["sub_scenario"] == "single_talk_owner"]
    single_owner_short = [r for r in single_owner if r["has_short"]]
    single_imp = [r for r in records if r["sub_scenario"] == "single_talk_impostor"]

    def _is_hard_impostor(rec: dict[str, Any]) -> bool:
        kind = rec["impostor_kind"]
        return ("hard" in kind) or ("partner" in kind) or ("same_short" in kind)

    imp_dt_all = [r for r in records if r["scenario"] == "impostor_dt"]
    imp_dt_hard = [r for r in imp_dt_all if _is_hard_impostor(r)]
    imp_dt_rand = [r for r in imp_dt_all if not _is_hard_impostor(r)]
    imp_dt_short = [r for r in imp_dt_all if r["has_short"]]

    pure_echo_all = [r for r in records if r["scenario"] == "pure_echo"]
    pure_echo_same = [r for r in pure_echo_all if r["sub_scenario"] == "pure_echo_same_timbre"]
    pure_echo_std = [r for r in pure_echo_all if r["sub_scenario"] != "pure_echo_same_timbre"]
    pure_noise = [r for r in records if r["scenario"] == "pure_noise"]
    relay_recs = [r for r in records if r["scenario"] == "relay_overlap"]
    uncond_recs = [r for r in records if r["scenario"] == "uncond_aec"]

    # Frame-level EER on active near-end frames (overall, pure cos, single-talk, double-talk)
    pos_spk_scores = 1.0 / (1.0 + np.exp(-np.clip(spk_logits_cat[spk_labels_cat > 0.5], -40.0, 40.0)))
    neg_spk_scores = 1.0 / (1.0 + np.exp(-np.clip(spk_logits_cat[spk_labels_cat <= 0.5], -40.0, 40.0)))
    frame_spk_eer, _ = compute_eer(pos_spk_scores, neg_spk_scores)
    frame_cos_eer, _ = compute_eer(spk_cos_cat[spk_labels_cat > 0.5], spk_cos_cat[spk_labels_cat <= 0.5]) if spk_cos_cat.size else (1.0, 0.0)

    if st_spk_logits:
        st_l = np.concatenate(st_spk_logits)
        st_y = np.concatenate(st_spk_labels)
        st_eer, _ = compute_eer(st_l[st_y > 0.5], st_l[st_y <= 0.5])
    else:
        st_eer = 1.0
    if dt_spk_logits:
        dt_l = np.concatenate(dt_spk_logits)
        dt_y = np.concatenate(dt_spk_labels)
        dt_eer, _ = compute_eer(dt_l[dt_y > 0.5], dt_l[dt_y <= 0.5])
    else:
        dt_eer = 1.0

    clip_eer_all, _ = compute_eer(np.array(clip_pos_scores_dt), np.array(clip_neg_scores_imp_all))
    clip_eer_hard, _ = compute_eer(np.array(clip_pos_scores_dt), np.array(clip_neg_scores_imp_hard))
    clip_eer_rand, _ = compute_eer(np.array(clip_pos_scores_dt), np.array(clip_neg_scores_imp_rand))

    # Calibration ECE & Brier
    tgt_probs_cat = np.concatenate(all_tgt_probs) if all_tgt_probs else np.zeros(0, dtype=np.float32)
    tgt_labels_cat = np.concatenate(all_tgt_labels) if all_tgt_labels else np.zeros(0, dtype=np.float32)
    near_probs_cat = np.concatenate(all_near_probs) if all_near_probs else np.zeros(0, dtype=np.float32)
    near_labels_cat = np.concatenate(all_near_labels) if all_near_labels else np.zeros(0, dtype=np.float32)

    tgt_ece, tgt_brier = compute_ece_brier(tgt_labels_cat, tgt_probs_cat)
    spk_cal_probs = 1.0 / (1.0 + np.exp(-np.clip(spk_logits_cat / temperature, -40.0, 40.0)))
    spk_ece, spk_brier = compute_ece_brier(spk_labels_cat, spk_cal_probs)

    uncond_max_target = max((float(np.max(np.abs(r["p_target"]))) for r in uncond_recs), default=0.0)

    # Relay AP
    relay_ap = (
        compute_binary_ap(
            np.concatenate([r["y_target"] for r in relay_recs]),
            np.concatenate([r["p_target"] for r in relay_recs]),
        )
        if relay_recs
        else 0.0
    )

    # SER bucketing for Owner DT
    ser_buckets = {}
    for label, lo, hi in (("low_-12_-6", -99.0, -6.0), ("mid_-6_0", -6.0, 0.0), ("high_0_10", 0.0, 99.0)):
        sub = [r for r in owner_dt_std if lo <= r["ser_db"] < hi]
        ser_buckets[label] = _eval_positive_events(sub, thr_fast, mode="fast", prob_key="p_target_cal")

    return {
        "total_clips": len(records),
        "operating_threshold": thr_fast,
        "calibrated_temperature": temperature,
        "uncond_p_target_max_abs": uncond_max_target,
        "frame_metrics": {
            "p_near_ap": round(compute_binary_ap(near_labels_cat, near_probs_cat), 4),
            "p_target_ap": round(compute_binary_ap(tgt_labels_cat, tgt_probs_cat), 4),
            "p_spk_active_frame_eer": round(frame_spk_eer, 4),
            "p_spk_cos_frame_eer": round(frame_cos_eer, 4),
            "single_talk_frame_eer": round(st_eer, 4),
            "double_talk_frame_eer": round(dt_eer, 4),
            "relay_p_target_ap": round(relay_ap, 4),
        },
        "clip_eer": {
            "owner_dt_vs_impostor_all": round(clip_eer_all, 4),
            "owner_dt_vs_impostor_hard": round(clip_eer_hard, 4),
            "owner_dt_vs_impostor_random": round(clip_eer_rand, 4),
        },
        "calibration": {
            "p_target_ece": round(tgt_ece, 4),
            "p_target_brier": round(tgt_brier, 4),
            "p_spk_cal_ece": round(spk_ece, 4),
            "p_spk_cal_brier": round(spk_brier, 4),
        },
        "positive_fast_3hop": {
            "owner_dt_all": _eval_positive_events(owner_dt_all, thr_fast, mode="fast", prob_key="p_target_cal"),
            "owner_dt_normal": _eval_positive_events(owner_dt_normal, thr_fast, mode="fast", prob_key="p_target_cal"),
            "owner_dt_short": _eval_positive_events(owner_dt_short, thr_fast, mode="fast", prob_key="p_target_cal"),
            "same_timbre_owner_dt": _eval_positive_events(same_timbre_pos, thr_fast, mode="fast", prob_key="p_target_cal"),
            "single_talk_owner": _eval_positive_events(single_owner, thr_fast, mode="fast", prob_key="p_target_cal"),
            "single_talk_owner_short": _eval_positive_events(single_owner_short, thr_fast, mode="fast", prob_key="p_target_cal"),
            "owner_dt_by_ser": ser_buckets,
        },
        "positive_prod_accumulator": {
            "owner_dt_all": _eval_positive_events(owner_dt_all, thr_fast, mode="prod", prob_key="p_target_cal"),
            "owner_dt_normal": _eval_positive_events(owner_dt_normal, thr_fast, mode="prod", prob_key="p_target_cal"),
            "owner_dt_short": _eval_positive_events(owner_dt_short, thr_fast, mode="prod", prob_key="p_target_cal"),
        },
        "negative_fast_3hop": {
            "impostor_dt_all": _eval_negative_clips(imp_dt_all, thr_fast, mode="fast", prob_key="p_target_cal"),
            "impostor_dt_random": _eval_negative_clips(imp_dt_rand, thr_fast, mode="fast", prob_key="p_target_cal"),
            "impostor_dt_hard": _eval_negative_clips(imp_dt_hard, thr_fast, mode="fast", prob_key="p_target_cal"),
            "impostor_dt_short": _eval_negative_clips(imp_dt_short, thr_fast, mode="fast", prob_key="p_target_cal"),
            "single_talk_impostor": _eval_negative_clips(single_imp, thr_fast, mode="fast", prob_key="p_target_cal"),
            "pure_echo_all_target": _eval_negative_clips(pure_echo_all, thr_fast, mode="fast", prob_key="p_target_cal"),
            "pure_echo_all_near": _eval_negative_clips(pure_echo_all, 0.55, mode="fast", prob_key="p_near"),
            "pure_echo_same_timbre_target": _eval_negative_clips(pure_echo_same, thr_fast, mode="fast", prob_key="p_target_cal"),
            "pure_echo_standard_target": _eval_negative_clips(pure_echo_std, thr_fast, mode="fast", prob_key="p_target_cal"),
            "pure_noise_target": _eval_negative_clips(pure_noise, thr_fast, mode="fast", prob_key="p_target_cal"),
        },
        "negative_prod_accumulator": {
            "impostor_dt_all": _eval_negative_clips(imp_dt_all, thr_fast, mode="prod", prob_key="p_target_cal"),
            "impostor_dt_random": _eval_negative_clips(imp_dt_rand, thr_fast, mode="prod", prob_key="p_target_cal"),
            "impostor_dt_hard": _eval_negative_clips(imp_dt_hard, thr_fast, mode="prod", prob_key="p_target_cal"),
            "pure_echo_all_target": _eval_negative_clips(pure_echo_all, thr_fast, mode="prod", prob_key="p_target_cal"),
            "pure_echo_all_near": _eval_negative_clips(pure_echo_all, 0.55, mode="prod", prob_key="p_near"),
            "pure_echo_same_timbre_target": _eval_negative_clips(pure_echo_same, thr_fast, mode="prod", prob_key="p_target_cal"),
            "pure_noise_target": _eval_negative_clips(pure_noise, thr_fast, mode="prod", prob_key="p_target_cal"),
        },
    }
