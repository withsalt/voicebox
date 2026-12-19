from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort


def benchmark_onnx(
    onnx_path: Path,
    *,
    warmup: int = 200,
    iterations: int = 2000,
    intra_threads: int = 1,
    stability_hops: int = 0,
) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    in_infos = session.get_inputs()
    out_infos = session.get_outputs()
    in_names = [i.name for i in in_infos]
    out_names = [o.name for o in out_infos]

    rng = np.random.default_rng(20261218)
    state_buffers: dict[str, np.ndarray] = {}
    for inp in in_infos:
        shape = [int(d) for d in inp.shape]
        if inp.name == "speaker_embedding":
            v = rng.normal(0.0, 1.0, shape).astype(np.float32)
            v /= np.linalg.norm(v)
            state_buffers[inp.name] = v
        elif inp.name in ("has_speaker", "has_after_aec"):
            state_buffers[inp.name] = np.ones(shape, dtype=np.float32)
        elif inp.name in ("microphone", "render", "microphone_after_aec"):
            state_buffers[inp.name] = rng.normal(0.0, 0.08, shape).astype(np.float32)
        else:
            state_buffers[inp.name] = np.zeros(shape, dtype=np.float32)

    state_pairs = [
        ("state_near_in", "state_near_out"),
        ("state_spk_in", "state_spk_out"),
        ("state_cmn_in", "state_cmn_out"),
    ]
    active_pairs = [(si, out_names.index(so)) for si, so in state_pairs if si in state_buffers and so in out_names]

    # Warmup
    for _ in range(warmup):
        outs = session.run(out_names, state_buffers)
        for si, oi in active_pairs:
            state_buffers[si] = outs[oi]

    # Pre-generate ring of input frames to avoid RNG overhead inside timing loop
    ring_n = 256
    mic_ring = rng.normal(0.0, 0.08, (ring_n, 1, 640)).astype(np.float32)
    ren_ring = rng.normal(0.0, 0.08, (ring_n, 1, 640)).astype(np.float32)
    has_post = "microphone_after_aec" in state_buffers
    post_ring = rng.normal(0.0, 0.05, (ring_n, 1, 640)).astype(np.float32) if has_post else None

    lat_ms = np.empty(iterations, dtype=np.float64)
    for idx in range(iterations):
        r = idx & (ring_n - 1)
        state_buffers["microphone"] = mic_ring[r]
        state_buffers["render"] = ren_ring[r]
        if has_post and post_ring is not None:
            state_buffers["microphone_after_aec"] = post_ring[r]
        t0 = time.perf_counter()
        outs = session.run(out_names, state_buffers)
        lat_ms[idx] = (time.perf_counter() - t0) * 1000.0
        for si, oi in active_pairs:
            state_buffers[si] = outs[oi]

    stability_ok = True
    if stability_hops > 0:
        for idx in range(stability_hops):
            r = idx & (ring_n - 1)
            state_buffers["microphone"] = mic_ring[r]
            state_buffers["render"] = ren_ring[r]
            if has_post and post_ring is not None:
                state_buffers["microphone_after_aec"] = post_ring[r]
            outs = session.run(out_names, state_buffers)
            for si, oi in active_pairs:
                state_buffers[si] = outs[oi]
            if (idx & 1023) == 0:
                if not all(np.all(np.isfinite(o)) for o in outs):
                    stability_ok = False
                    break

    meta = dict(session.get_modelmeta().custom_metadata_map)
    return {
        "onnx": str(onnx_path),
        "onnx_size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 3),
        "intra_threads": intra_threads,
        "iterations": iterations,
        "inputs": [(i.name, list(i.shape)) for i in in_infos],
        "outputs": [(o.name, list(o.shape)) for o in out_infos],
        "mean_ms": round(float(np.mean(lat_ms)), 4),
        "p50_ms": round(float(np.percentile(lat_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(lat_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(lat_ms, 99)), 4),
        "p999_ms": round(float(np.percentile(lat_ms, 99.9)), 4),
        "hop_budget_20ms_pct_mean": round(100.0 * float(np.mean(lat_ms)) / 20.0, 2),
        "hop_budget_20ms_pct_p99": round(100.0 * float(np.percentile(lat_ms, 99)) / 20.0, 2),
        "stability_hops": stability_hops,
        "stability_all_finite": stability_ok,
        "speaker_arch": meta.get("speaker_arch", ""),
        "mic_norm_mode": meta.get("mic_norm_mode", ""),
        "total_parameters": meta.get("total_parameters", ""),
        "streaming_mmacs_per_second": meta.get("streaming_mmacs_per_second", ""),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Speaker-Conditioned DTD ONNX CPU latency.")
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--stability-hops", type=int, default=0, help="e.g. 90000 for 30-min continuous stability check")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = benchmark_onnx(
        args.onnx,
        warmup=args.warmup,
        iterations=args.iterations,
        intra_threads=args.threads,
        stability_hops=args.stability_hops,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
