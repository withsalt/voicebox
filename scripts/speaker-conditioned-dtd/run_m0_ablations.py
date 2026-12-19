from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from benchmark_speaker_dtd_onnx import benchmark_onnx
from export_speaker_dtd_onnx import export_checkpoint

SCRIPT_DIR = Path(__file__).resolve().parent
PYTHON_EXE = sys.executable


def _run_train(
    *,
    run_name: str,
    train_manifest: Path,
    val_manifest: Path,
    emb_dir: Path,
    out_root: Path,
    arch: str,
    mic_norm: str,
    w_emb_win: float,
    epochs: int,
    batch_size: int,
    num_workers: int,
) -> dict[str, Any]:
    run_dir = out_root / run_name
    val_rep_path = run_dir / "validation_report.json"
    hist_path = run_dir / "history.json"
    if val_rep_path.is_file() and hist_path.is_file() and (run_dir / "best.pt").is_file():
        print(f"[M0] Reusing completed run: {run_name}", flush=True)
    else:
        cmd = [
            PYTHON_EXE,
            str(SCRIPT_DIR / "train_speaker_dtd.py"),
            "--train-manifest", str(train_manifest),
            "--val-manifest", str(val_manifest),
            "--emb-dir", str(emb_dir),
            "--out-dir", str(run_dir),
            "--speaker-arch", arch,
            "--mic-norm-mode", mic_norm,
            "--w-emb-win", str(w_emb_win),
            "--epochs", str(epochs),
            "--patience", str(epochs),
            "--batch-size", str(batch_size),
            "--num-workers", str(num_workers),
        ]
        print(f"\n=== [M0] Running {run_name} ({arch} / {mic_norm} / w_emb={w_emb_win}) ===", flush=True)
        subprocess.run(cmd, check=True)

    rep = json.loads(val_rep_path.read_text(encoding="utf-8"))
    hist = json.loads(hist_path.read_text(encoding="utf-8"))
    vr = rep["validation_report"]
    avg_step_s = sum(h["sec_per_step"] for h in hist) / max(1, len(hist))
    max_vram = max((h["peak_vram_mb"] for h in hist), default=0.0)
    max_commit = max((h["mem"]["commit_used_pct"] for h in hist), default=-1.0)
    return {
        "run_name": run_name,
        "arch": arch,
        "mic_norm": mic_norm,
        "w_emb_win": w_emb_win,
        "best_epoch": rep["best_epoch"],
        "total_params": rep["complexity"]["total_parameters"],
        "trainable_params": rep["complexity"]["trainable_parameters"],
        "mmacs_per_sec": round(rep["complexity"]["total_macs_per_second"] / 1e6, 2),
        "avg_sec_per_step": round(avg_step_s, 3),
        "peak_vram_mb": max_vram,
        "peak_commit_pct": max_commit,
        "thr": vr["operating_threshold"],
        "temp": vr["calibrated_temperature"],
        "frame_spk_eer": vr["frame_metrics"]["p_spk_active_frame_eer"],
        "p_target_ap": vr["frame_metrics"]["p_target_ap"],
        "relay_ap": vr["frame_metrics"]["relay_p_target_ap"],
        "clip_eer_all": vr["clip_eer"]["owner_dt_vs_impostor_all"],
        "clip_eer_hard": vr["clip_eer"]["owner_dt_vs_impostor_hard"],
        "clip_eer_rand": vr["clip_eer"]["owner_dt_vs_impostor_random"],
        "owner_dt_rec": vr["positive_fast_3hop"]["owner_dt_all"]["recall"],
        "owner_dt_p50_ms": vr["positive_fast_3hop"]["owner_dt_all"]["latency_p50_ms"],
        "owner_dt_p95_ms": vr["positive_fast_3hop"]["owner_dt_all"]["latency_p95_ms"],
        "short_dt_rec": vr["positive_fast_3hop"]["owner_dt_short"]["recall"],
        "same_timbre_dt_rec": vr["positive_fast_3hop"]["same_timbre_owner_dt"]["recall"],
        "single_owner_short_rec": vr["positive_fast_3hop"]["single_talk_owner_short"]["recall"],
        "imp_dt_far": vr["negative_fast_3hop"]["impostor_dt_all"]["clip_far"],
        "imp_hard_far": vr["negative_fast_3hop"]["impostor_dt_hard"]["clip_far"],
        "imp_rand_far": vr["negative_fast_3hop"]["impostor_dt_random"]["clip_far"],
        "echo_same_far": vr["negative_fast_3hop"]["pure_echo_same_timbre_target"]["clip_far"],
        "echo_std_far": vr["negative_fast_3hop"]["pure_echo_standard_target"]["clip_far"],
        "noise_far": vr["negative_fast_3hop"]["pure_noise_target"]["clip_far"],
        "ece": vr["calibration"]["p_target_ece"],
        "brier": vr["calibration"]["p_target_brier"],
        "checkpoint": str(run_dir / "best.pt"),
    }


def _rank_row(r: dict[str, Any]) -> tuple[float, ...]:
    # Lower EER + higher target AP + higher short recall + lower latency
    return (
        round(1.0 - r["clip_eer_hard"], 4),
        round(1.0 - r["frame_spk_eer"], 4),
        round(r["p_target_ap"], 4),
        round(0.5 * r["owner_dt_rec"] + 0.5 * r["short_dt_rec"], 4),
        round(-r["owner_dt_p50_ms"], 1),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Execute M0 feature probe, architecture & loss ablations + ONNX benchmarks.")
    parser.add_argument("--poc-root", type=Path, default=Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\poc_data"))
    parser.add_argument("--emb-dir", type=Path, default=Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\poc_embeddings"))
    parser.add_argument("--out-root", type=Path, default=Path(r"E:\Projects\render-aware-dtd\artifacts-speaker-dtd-v1\m0"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    train_m = args.poc_root / "manifests" / "train.jsonl"
    val_m = args.poc_root / "manifests" / "validation.jsonl"

    results: list[dict[str, Any]] = []
    common = dict(
        train_manifest=train_m,
        val_manifest=val_m,
        emb_dir=args.emb_dir,
        out_root=args.out_root,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Axis 1: Frozen feature probes + MicNorm ablation on Arch-A
    r_probe_none = _run_train(run_name="01_probe_none", arch="probe_linear", mic_norm="none", w_emb_win=0.0, **common)
    r_probe_cmvn = _run_train(run_name="02_probe_freq_cmvn", arch="probe_linear", mic_norm="freq_cmvn", w_emb_win=0.0, **common)
    r_a_none = _run_train(run_name="03_arch_a_none", arch="arch_a", mic_norm="none", w_emb_win=0.0, **common)
    r_a_cmvn = _run_train(run_name="04_arch_a_freq_cmvn", arch="arch_a", mic_norm="freq_cmvn", w_emb_win=0.0, **common)
    r_a_ema = _run_train(run_name="05_arch_a_freq_ema_cmn", arch="arch_a", mic_norm="freq_ema_cmn", w_emb_win=0.0, **common)
    results.extend([r_probe_none, r_probe_cmvn, r_a_none, r_a_cmvn, r_a_ema])

    best_norm_row = max([r_a_none, r_a_cmvn, r_a_ema], key=_rank_row)
    best_norm = best_norm_row["mic_norm"]
    print(f"\n>>> [M0 Axis 1 Winner] mic_norm={best_norm} (from {best_norm_row['run_name']})", flush=True)

    # Axis 2: Speaker branch architecture depth (Arch-B 192x1 vs Arch-C 256x1+pool vs Arch-A 256x2)
    r_b = _run_train(run_name=f"06_arch_b_{best_norm}", arch="arch_b", mic_norm=best_norm, w_emb_win=0.0, **common)
    r_c = _run_train(run_name=f"07_arch_c_{best_norm}", arch="arch_c", mic_norm=best_norm, w_emb_win=0.0, **common)
    results.extend([r_b, r_c])

    best_arch_row = max([best_norm_row, r_b, r_c], key=_rank_row)
    best_arch = best_arch_row["arch"]
    print(f"\n>>> [M0 Axis 2 Winner] arch={best_arch} (from {best_arch_row['run_name']})", flush=True)

    # Axis 3: Windowed causal-pooled embedding alignment ablation (0.0 vs 0.05 vs 0.10)
    r_emb05 = _run_train(run_name=f"08_{best_arch}_{best_norm}_emb005", arch=best_arch, mic_norm=best_norm, w_emb_win=0.05, **common)
    r_emb10 = _run_train(run_name=f"09_{best_arch}_{best_norm}_emb010", arch=best_arch, mic_norm=best_norm, w_emb_win=0.10, **common)
    results.extend([r_emb05, r_emb10])

    overall_winner = max([best_arch_row, r_emb05, r_emb10], key=_rank_row)
    print(f"\n>>> [M0 Overall Winner] {overall_winner['run_name']} ({overall_winner['arch']} / {overall_winner['mic_norm']} / w_emb={overall_winner['w_emb_win']})", flush=True)

    # Export ONNX Contract v2 & 1-thread CPU benchmark for all 3 architectures (Arch-A, Arch-B, Arch-C) + overall winner
    bench_targets = [best_norm_row, r_b, r_c]
    if overall_winner["run_name"] not in {x["run_name"] for x in bench_targets}:
        bench_targets.append(overall_winner)

    onnx_benchmarks: list[dict[str, Any]] = []
    export_dir = args.out_root / "onnx_benchmarks"
    export_dir.mkdir(parents=True, exist_ok=True)
    for row in bench_targets:
        out_onnx = export_dir / f"{row['run_name']}.onnx"
        exp = export_checkpoint(Path(row["checkpoint"]), out_onnx, parity_frames=200)
        bm = benchmark_onnx(out_onnx, warmup=200, iterations=2000, intra_threads=1)
        bm["run_name"] = row["run_name"]
        bm["parity_max_p_near"] = exp["parity"]["p_near_max_abs"]
        bm["parity_max_p_target"] = exp["parity"]["p_target_max_abs"]
        bm["parity_max_state_near"] = exp["parity"]["state_near_max_abs"]
        bm["parity_max_state_spk"] = exp["parity"]["state_spk_max_abs"]
        bm["parity_passed"] = exp["parity"]["passed"]
        onnx_benchmarks.append(bm)

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "axis1_winner_mic_norm": best_norm,
        "axis2_winner_arch": best_arch,
        "overall_winner": overall_winner,
        "ablation_rows": results,
        "onnx_benchmarks": onnx_benchmarks,
    }
    (args.out_root / "m0_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Render concise M0_REPORT.md
    lines = [
        "# M0 轻量 PoC 与消融验证报告",
        "",
        f"- **总耗时**：{summary['elapsed_seconds']:.1f} s",
        f"- **锁定最优组合**：`{overall_winner['run_name']}` (`arch={overall_winner['arch']}`, `mic_norm={overall_winner['mic_norm']}`, `w_emb_win={overall_winner['w_emb_win']}`)",
        "",
        "## 1. 消融对比表（Unseen Validation 600 clips / 82 说话人）",
        "",
        "| Run | Arch | MicNorm | λ_emb | Params | MMAC/s | s/step | VRAM(MB) | Commit% | fEER | cEER_all | cEER_hard | p_tgt AP | OwnDT Rec | Short Rec | P50(ms) | ImpFAR | EchoSameFAR | ECE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r['run_name']} | {r['arch']} | {r['mic_norm']} | {r['w_emb_win']} | {r['total_params']:,} | {r['mmacs_per_sec']:.1f} | "
            f"{r['avg_sec_per_step']:.3f} | {r['peak_vram_mb']:.0f} | {r['peak_commit_pct']:.1f} | "
            f"{r['frame_spk_eer']:.4f} | {r['clip_eer_all']:.4f} | {r['clip_eer_hard']:.4f} | {r['p_target_ap']:.4f} | "
            f"{r['owner_dt_rec']:.3f} | {r['short_dt_rec']:.3f} | {r['owner_dt_p50_ms']:.0f} | "
            f"{r['imp_dt_far']:.3f} | {r['echo_same_far']:.3f} | {r['ece']:.4f} |"
        )
    lines.extend([
        "",
        "## 2. ONNX Contract v2 导出、200 帧一致与 1-Thread CPU 延迟基准",
        "",
        "| Run | Size(MB) | 200f Parity | mean(ms) | p50(ms) | p95(ms) | p99(ms) | p999(ms) | % of 20ms hop (p99) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for b in onnx_benchmarks:
        p_ok = "PASS" if b["parity_passed"] else "FAIL"
        lines.append(
            f"| {b['run_name']} | {b['onnx_size_mb']:.2f} | {p_ok} ({b['parity_max_p_target']:.1e}) | "
            f"{b['mean_ms']:.4f} | {b['p50_ms']:.4f} | {b['p95_ms']:.4f} | {b['p99_ms']:.4f} | {b['p999_ms']:.4f} | {b['hop_budget_20ms_pct_p99']:.2f}% |"
        )
    (args.out_root / "M0_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nM0 report written to: {args.out_root / 'M0_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
