from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from acoustic_synthesis import (
    SEQUENCE_SAMPLES,
    SAMPLE_RATE,
    SynthesisPools,
    load_synthesis_pools,
    synthesize_example,
    synthesize_example_dual,
)

DEFAULT_V5_MANIFESTS = Path(r"E:\Projects\render-aware-dtd\datasets\render-aware-dtd-v5\manifests")

_POOLS: SynthesisPools | None = None


def _init_worker(catalog_path: str, emb_index_path: str, v5_manifests: str, split: str) -> None:
    global _POOLS
    _POOLS = load_synthesis_pools(Path(catalog_path), Path(emb_index_path), Path(v5_manifests), split)


def _generate_chunk(
    args_tuple: tuple[str, str, list[tuple[int, int, str | None, bool | None]], bool, bool, str | None, float, str],
) -> list[dict[str, Any]]:
    assert _POOLS is not None
    out_root_str, split, tasks, dual_tap, compact_train, apm_profile, causal_hw_prob, aec_frontend = args_tuple
    out_root = Path(out_root_str)
    rows: list[dict[str, Any]] = []
    is_train = split == "train"

    for index, seed, forced_scenario, forced_short in tasks:
        shard = f"{index // 1000:03d}"
        wav_dir = out_root / "materialized" / split / shard
        wav_dir.mkdir(parents=True, exist_ok=True)
        wav_path = wav_dir / f"{index:08d}.wav"

        if dual_tap:
            wav5, meta = synthesize_example_dual(
                _POOLS,
                seed=seed,
                forced_scenario=forced_scenario,
                forced_short=forced_short,
                is_train=is_train,
                forced_apm_profile=apm_profile,
                allow_fallback_dropout=is_train,
                causal_hw_prob=causal_hw_prob,
                aec_frontend=aec_frontend,
            )
            wav_out = wav5[:, :3] if (is_train and compact_train) else wav5
            sf.write(str(wav_path), wav_out, SAMPLE_RATE, subtype="PCM_16")
        else:
            wav4, meta = synthesize_example(
                _POOLS,
                seed=seed,
                forced_scenario=forced_scenario,
                forced_short=forced_short,
            )
            sf.write(str(wav_path), wav4, SAMPLE_RATE, subtype="PCM_16")
        meta["index"] = index
        meta["seed"] = seed
        meta["split"] = split
        meta["wav_path"] = str(wav_path)
        rows.append(meta)
    return rows


def build_stratified_test_plan(total: int) -> list[tuple[str | None, bool | None]]:
    """Stratified evaluation plan guaranteeing thick sample counts for every rare gate bucket."""
    # Exact proportions summing to 1.00 across 4,800 clips (>=10.5 hours total exposure):
    # - 18% owner_dt normal (864)
    # - 12% owner_dt short 200-600ms (576)
    # - 6%  same_timbre_owner_dt positive (288)
    # - 14% impostor_dt normal (672)
    # - 8%  impostor_dt short (384)
    # - 10% single_talk short/normal (480)
    # - 8%  relay_overlap (384)
    # - 14% pure_echo incl same-timbre (672)
    # - 6%  pure_noise (288)
    # - 4%  uncond_aec (192)
    buckets: list[tuple[str, bool | None, float]] = [
        ("owner_dt", False, 0.18),
        ("owner_dt", True, 0.12),
        ("same_timbre_owner_dt", None, 0.06),
        ("impostor_dt", False, 0.14),
        ("impostor_dt", True, 0.08),
        ("single_talk", None, 0.10),
        ("relay_overlap", False, 0.08),
        ("pure_echo", False, 0.14),
        ("pure_noise", False, 0.06),
        ("uncond_aec", False, 0.04),
    ]
    plan: list[tuple[str | None, bool | None]] = []
    for scen, sh, frac in buckets:
        n = int(round(total * frac))
        plan.extend([(scen, sh)] * n)
    while len(plan) < total:
        plan.append(("owner_dt", False))
    return plan[:total]


def generate_split(
    *,
    catalog: Path,
    emb_index: Path,
    v5_manifests: Path,
    out_root: Path,
    split: str,
    count: int,
    base_seed: int,
    workers: int,
    stratified: bool = False,
    dual_tap: bool = False,
    compact_train: bool = False,
    apm_profile: str | None = None,
    causal_hw_prob: float = 0.78,
    aec_frontend: str = "linear_pbfdaf",
) -> dict[str, Any]:
    if count <= 0:
        return {"count": 0}
    t0 = time.perf_counter()
    split_offset = {"train": 0, "validation": 1_000_000_007, "test": 2_000_000_011}[split]
    plan = build_stratified_test_plan(count) if stratified else [(None, None)] * count

    all_tasks = [
        (i, base_seed + split_offset + i * 104_729, plan[i][0], plan[i][1])
        for i in range(count)
    ]
    chunk_size = max(16, min(128, count // max(1, workers * 4) + 1))
    chunks = [
        (str(out_root), split, all_tasks[i : i + chunk_size], dual_tap, compact_train, apm_profile, causal_hw_prob, aec_frontend)
        for i in range(0, count, chunk_size)
    ]

    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(catalog), str(emb_index), str(v5_manifests), split),
    ) as pool:
        futures = [pool.submit(_generate_chunk, ch) for ch in chunks]
        for fut in as_completed(futures):
            all_rows.extend(fut.result())
            if len(all_rows) % max(400, chunk_size * 4) < chunk_size or len(all_rows) == count:
                elapsed = time.perf_counter() - t0
                rate = len(all_rows) / max(elapsed, 1e-6)
                print(f"[prepare:{split}] {len(all_rows)}/{count} ({rate:.1f} clips/s, {elapsed:.1f}s)", flush=True)

    all_rows.sort(key=lambda r: int(r["index"]))
    manifests_dir = out_root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    mpath = manifests_dir / f"{split}.jsonl"
    with mpath.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    scen_counts = Counter(r["scenario"] for r in all_rows)
    sub_counts = Counter(r["sub_scenario"] for r in all_rows)
    imp_kinds = Counter(r["impostor_kind"] for r in all_rows if r["impostor_kind"])
    short_cnt = sum(1 for r in all_rows if r["has_short_utterance"])
    duck_cnt = sum(1 for r in all_rows if r["ducking_applied"])
    return {
        "count": len(all_rows),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "exposure_hours": round(len(all_rows) * 8.0 / 3600.0, 2),
        "manifest": str(mpath),
        "scenario_counts": dict(sorted(scen_counts.items())),
        "sub_scenario_counts": dict(sorted(sub_counts.items())),
        "impostor_kind_counts": dict(sorted(imp_kinds.items())),
        "short_utterance_clips": short_cnt,
        "ducking_applied_clips": duck_cnt,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Materialize 4-channel 8s 16kHz Speaker-Conditioned DTD dataset.")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--emb-index", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--v5-manifests", type=Path, default=DEFAULT_V5_MANIFESTS)
    parser.add_argument("--train-count", type=int, default=3600)
    parser.add_argument("--val-count", type=int, default=600)
    parser.add_argument("--test-count", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261218)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--dual-tap", action="store_true", help="Generate real shipping WebRTC-APM CaptureAfterAec dual-tap WAVs")
    parser.add_argument("--compact-train-wav", action="store_true", help="Save 3-ch (mic_before, render, mic_after_aec) for train split to save disk")
    parser.add_argument("--apm-profile", type=str, default=None, help="Force specific WebRTC APM profile when --aec-frontend webrtc_apm")
    parser.add_argument("--aec-frontend", choices=["linear_pbfdaf", "webrtc_apm"], default="linear_pbfdaf", help="Dual-tap AEC frontend")
    parser.add_argument("--causal-hw-prob", type=float, default=0.78, help="Fraction of far-end clips using causal hardware path vs non-stationary stress")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.dual_tap:
        ch_desc = (
            ["microphone_before_aec", "render_aligned", f"microphone_{args.aec_frontend}"]
            if args.compact_train_wav
            else ["microphone_before_aec", "render_aligned", f"microphone_{args.aec_frontend}", "propagated_nearend_gain_aligned", "propagated_target_gain_aligned"]
        )
    else:
        ch_desc = ["microphone_post_hpf_pre_aec", "render_aligned", "propagated_nearend_gain_aligned", "propagated_target_gain_aligned"]
    summary: dict[str, Any] = {
        "catalog": str(args.catalog),
        "emb_index": str(args.emb_index),
        "seed": args.seed,
        "sample_rate": SAMPLE_RATE,
        "sequence_samples": SEQUENCE_SAMPLES,
        "dual_tap": bool(args.dual_tap),
        "aec_frontend": str(args.aec_frontend),
        "compact_train_wav": bool(args.compact_train_wav),
        "causal_hw_prob": float(args.causal_hw_prob),
        "channels": 5 if args.dual_tap else 4,
        "channel_layout": ch_desc,
        "splits": {},
    }
    if args.train_count > 0:
        summary["splits"]["train"] = generate_split(
            catalog=args.catalog,
            emb_index=args.emb_index,
            v5_manifests=args.v5_manifests,
            out_root=args.out_root,
            split="train",
            count=args.train_count,
            base_seed=args.seed,
            workers=args.workers,
            stratified=False,
            dual_tap=args.dual_tap,
            compact_train=args.compact_train_wav,
            apm_profile=args.apm_profile,
            causal_hw_prob=args.causal_hw_prob,
            aec_frontend=args.aec_frontend,
        )
    if args.val_count > 0:
        summary["splits"]["validation"] = generate_split(
            catalog=args.catalog,
            emb_index=args.emb_index,
            v5_manifests=args.v5_manifests,
            out_root=args.out_root,
            split="validation",
            count=args.val_count,
            base_seed=args.seed,
            workers=args.workers,
            stratified=True,
            dual_tap=args.dual_tap,
            compact_train=False,
            apm_profile=args.apm_profile,
            causal_hw_prob=args.causal_hw_prob,
            aec_frontend=args.aec_frontend,
        )
    if args.test_count > 0:
        summary["splits"]["test"] = generate_split(
            catalog=args.catalog,
            emb_index=args.emb_index,
            v5_manifests=args.v5_manifests,
            out_root=args.out_root,
            split="test",
            count=args.test_count,
            base_seed=args.seed,
            workers=args.workers,
            stratified=True,
            dual_tap=args.dual_tap,
            compact_train=False,
            apm_profile=args.apm_profile,
            causal_hw_prob=args.causal_hw_prob,
            aec_frontend=args.aec_frontend,
        )
    (args.out_root / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
