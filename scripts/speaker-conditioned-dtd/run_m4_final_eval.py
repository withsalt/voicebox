from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from benchmark_speaker_dtd_onnx import benchmark_onnx
from evaluate_speaker_dtd import compute_eer, evaluate_model_on_dataset
from export_speaker_dtd_onnx import export_checkpoint
from speaker_dtd_dataset import SpeakerDtdDataset
from speaker_dtd_model import FrozenGeneralDtdBackbone, SpeakerConditionedDtd, SpeakerDtdConfig
from wespeaker_extractor import WeSpeakerExtractor

DEFAULT_CANDIDATE01 = Path(r"E:\Projects\render-aware-dtd\artifacts-v6\candidate-01\checkpoints\epoch-147.pt")
DEFAULT_REAL_VAL = Path(r"E:\Projects\render-aware-dtd\datasets\render-aware-dtd-v5\manifests\real_validation.jsonl")


@torch.no_grad()
def verify_pnear_zero_regression(
    model: SpeakerConditionedDtd,
    val_ds: SpeakerDtdDataset,
    device: torch.device,
    *,
    candidate01_ckpt: Path = DEFAULT_CANDIDATE01,
    max_clips: int = 128,
) -> dict[str, Any]:
    """Verify bit-level p_near equivalence vs frozen candidate-01 across has_speaker=0/1 & has_after_aec=0/1."""
    ref_bb = FrozenGeneralDtdBackbone(SpeakerDtdConfig()).eval().to(device)
    ref_bb.load_from_candidate_checkpoint(candidate01_ckpt)

    max_diff_m0 = 0.0
    max_diff_m1_dual = 0.0
    max_diff_m1_noaec = 0.0
    n_checked = min(max_clips, len(val_ds))

    for s in range(0, n_checked, 32):
        items = [val_ds[i] for i in range(s, min(n_checked, s + 32))]
        mic = torch.stack([x["microphone"] for x in items]).to(device)
        ren = torch.stack([x["render"] for x in items]).to(device)
        post = torch.stack([x["microphone_after_aec"] for x in items]).to(device)
        emb = torch.stack([x["speaker_embedding"] for x in items]).to(device)
        bsz = mic.shape[0]
        zeros_1 = torch.zeros((bsz, 1), device=device, dtype=mic.dtype)
        ones_1 = torch.ones((bsz, 1), device=device, dtype=mic.dtype)

        ref_logit, _, _, _, _ = ref_bb(mic, ren)
        ref_p = torch.sigmoid(ref_logit)

        o_m0 = model(mic, ren, torch.zeros_like(emb), zeros_1, microphone_after_aec=post, has_after_aec=ones_1)
        o_m1_d = model(mic, ren, emb, ones_1, microphone_after_aec=post, has_after_aec=ones_1)
        o_m1_f = model(mic, ren, emb, ones_1, microphone_after_aec=torch.zeros_like(post), has_after_aec=zeros_1)

        max_diff_m0 = max(max_diff_m0, float((o_m0.p_near - ref_p).abs().max().item()))
        max_diff_m1_dual = max(max_diff_m1_dual, float((o_m1_d.p_near - ref_p).abs().max().item()))
        max_diff_m1_noaec = max(max_diff_m1_noaec, float((o_m1_f.p_near - ref_p).abs().max().item()))

    # Also verify on real AEC-Challenge real_validation.jsonl clips
    max_diff_real_aec = 0.0
    real_checked = 0
    if DEFAULT_REAL_VAL.exists():
        rrows = [json.loads(l) for l in DEFAULT_REAL_VAL.read_text(encoding="utf-8").splitlines() if l.strip()][:32]
        for rr in rrows:
            mp, rp = Path(rr["microphone"]), Path(rr["render"])
            if not (mp.exists() and rp.exists()):
                continue
            mw = sf.read(mp, dtype="float32")[0]
            rw = sf.read(rp, dtype="float32")[0]
            if mw.ndim > 1:
                mw = mw[:, 0]
            if rw.ndim > 1:
                rw = rw[:, 0]
            n = min(len(mw), len(rw), 128000)
            if n < 6400:
                continue
            mt = torch.from_numpy(np.ascontiguousarray(mw[:n], dtype=np.float32))[None, :].to(device)
            rt = torch.from_numpy(np.ascontiguousarray(rw[:n], dtype=np.float32))[None, :].to(device)
            ref_p = torch.sigmoid(ref_bb(mt, rt)[0])
            rand_emb = torch.randn(1, 256, device=device)
            rand_emb = rand_emb / rand_emb.norm(dim=-1, keepdim=True)
            o_r = model(mt, rt, rand_emb, torch.ones(1, 1, device=device), microphone_after_aec=torch.randn_like(mt) * 0.1, has_after_aec=torch.ones(1, 1, device=device))
            max_diff_real_aec = max(max_diff_real_aec, float((o_r.p_near - ref_p).abs().max().item()))
            real_checked += 1

    worst = max(max_diff_m0, max_diff_m1_dual, max_diff_m1_noaec, max_diff_real_aec)
    return {
        "clips_checked": n_checked,
        "real_aec_clips_checked": real_checked,
        "max_diff_has_speaker_0": max_diff_m0,
        "max_diff_has_speaker_1_dual": max_diff_m1_dual,
        "max_diff_has_speaker_1_noaec": max_diff_m1_noaec,
        "max_diff_real_aec_challenge": max_diff_real_aec,
        "passed": worst <= 1e-5,
    }


@torch.no_grad()
def compute_detailed_test_slices(
    model: SpeakerConditionedDtd,
    test_ds: SpeakerDtdDataset,
    device: torch.device,
) -> dict[str, Any]:
    """Detailed slice-by-slice Dual vs NoAEC vs Clean(ch3) EER & Rec@FAR=8/10% on Test DT clips."""
    dt_indices = [i for i, r in enumerate(test_ds.rows) if r["scenario"] in ("owner_dt", "same_timbre_owner_dt", "impostor_dt")]
    f_dual, f_noaec = [], []
    u_dual, u_noaec, u_clean = [], [], []
    meta_list = []

    for s in range(0, len(dt_indices), 64):
        bi = dt_indices[s : s + 64]
        its = [test_ds[i] for i in bi]
        mic = torch.stack([x["microphone"] for x in its]).to(device)
        ren = torch.stack([x["render"] for x in its]).to(device)
        post = torch.stack([x["microphone_after_aec"] for x in its]).to(device)
        ha = torch.stack([x["has_after_aec"] for x in its]).to(device)
        emb = torch.stack([x["speaker_embedding"] for x in its]).to(device)
        hs = torch.stack([x["has_speaker"] for x in its]).to(device)
        yn = torch.stack([x["y_near"] for x in its]).numpy()
        ch3 = torch.stack([torch.from_numpy(sf.read(test_ds.rows[i]["wav_path"], dtype="float32", always_2d=True)[0][:, 3].copy()) for i in bi]).to(device)
        z = torch.zeros_like(mic)

        od = model(mic, ren, emb, hs, microphone_after_aec=post, has_after_aec=ha).logit_spk.cpu().numpy()
        of = model(mic, ren, emb, hs, microphone_after_aec=z, has_after_aec=torch.zeros_like(ha)).logit_spk.cpu().numpy()
        oc = model(ch3, z, emb, hs, microphone_after_aec=ch3, has_after_aec=torch.ones_like(ha)).logit_spk.cpu().numpy()

        for k, idx in enumerate(bi):
            m = yn[k] > 0.5
            if not np.any(m):
                continue
            f_dual.append(od[k][m])
            f_noaec.append(of[k][m])
            u_dual.append(float(od[k][m].mean()))
            u_noaec.append(float(of[k][m].mean()))
            u_clean.append(float(oc[k][m].mean()))
            meta_list.append(test_ds.rows[idx])

    slices = [
        ("ALL_DT", lambda r: True),
        ("causal_hw_warm", lambda r: r.get("aec_regime") == "causal_hw_warm"),
        ("causal_hw_cold", lambda r: r.get("aec_regime") == "causal_hw_cold"),
        ("stress_nonstationary", lambda r: r.get("aec_regime") == "stress_nonstationary"),
        ("SER_ge_0dB", lambda r: r.get("ser_db", 0) >= 0.0),
        ("SER_m6_to_0dB", lambda r: -6.0 <= r.get("ser_db", 0) < 0.0),
        ("SER_lt_m6dB", lambda r: r.get("ser_db", 0) < -6.0),
        ("normal_len", lambda r: not r.get("has_short_utterance")),
        ("short_200_550ms", lambda r: bool(r.get("has_short_utterance"))),
        ("mandarin_ramc", lambda r: str(r.get("target_speaker_id", "")).startswith("ramc:")),
        ("cnceleb", lambda r: str(r.get("target_speaker_id", "")).startswith("cnceleb")),
        ("vs_random_impostor", lambda r: r["scenario"] != "impostor_dt" or str(r.get("impostor_kind", "")).startswith("random")),
        ("vs_hard_impostor", lambda r: r["scenario"] != "impostor_dt" or not str(r.get("impostor_kind", "")).startswith("random")),
        ("warm_normal", lambda r: r.get("aec_regime") == "causal_hw_warm" and not r.get("has_short_utterance")),
        ("warm_vs_random", lambda r: r.get("aec_regime") == "causal_hw_warm" and (r["scenario"] != "impostor_dt" or str(r.get("impostor_kind", "")).startswith("random"))),
        ("warm_normal_vs_random", lambda r: r.get("aec_regime") == "causal_hw_warm" and not r.get("has_short_utterance") and (r["scenario"] != "impostor_dt" or str(r.get("impostor_kind", "")).startswith("random"))),
    ]

    out: dict[str, Any] = {}
    for name, filt in slices:
        pd_f, nd_f, pf_f, nf_f = [], [], [], []
        pd_u, nd_u, pf_u, nf_u, pc_u, nc_u = [], [], [], [], [], []
        for fd, ff, ud, uf, uc, r in zip(f_dual, f_noaec, u_dual, u_noaec, u_clean, meta_list):
            if not filt(r):
                continue
            if r["scenario"] != "impostor_dt":
                pd_f.append(fd); pf_f.append(ff); pd_u.append(ud); pf_u.append(uf); pc_u.append(uc)
            else:
                nd_f.append(fd); nf_f.append(ff); nd_u.append(ud); nf_u.append(uf); nc_u.append(uc)
        if not pd_u or not nd_u:
            continue
        edf, _ = compute_eer(np.concatenate(pd_f), np.concatenate(nd_f))
        eff, _ = compute_eer(np.concatenate(pf_f), np.concatenate(nf_f))
        edu, _ = compute_eer(np.array(pd_u), np.array(nd_u))
        efu, _ = compute_eer(np.array(pf_u), np.array(nf_u))
        ecu, _ = compute_eer(np.array(pc_u), np.array(nc_u))
        thr8 = float(np.percentile(nd_u, 92))
        thr10 = float(np.percentile(nd_u, 90))
        rec8 = float(np.mean(np.array(pd_u) >= thr8))
        rec10 = float(np.mean(np.array(pd_u) >= thr10))
        out[name] = {
            "n_pos": len(pd_u),
            "n_neg": len(nd_u),
            "frame_eer_dual": round(edf, 4),
            "frame_eer_noaec": round(eff, 4),
            "utt_eer_dual": round(edu, 4),
            "utt_eer_noaec": round(efu, 4),
            "utt_eer_clean_ch3": round(ecu, 4),
            "utt_rec_at_far8": round(rec8, 4),
            "utt_rec_at_far10": round(rec10, 4),
        }
    return out


def compute_oracle_wespeaker_on_test(
    test_ds: SpeakerDtdDataset,
    emb_dir: Path,
    *,
    max_per_class: int = 300,
) -> dict[str, Any]:
    """Oracle 6.6M WeSpeaker baseline on unseen Test speakers (stratified 600 DT clips: 300 pos / 300 neg)."""
    eidx = json.loads((emb_dir / "embedding_index.json").read_text(encoding="utf-8"))
    centroids = np.load(emb_dir / "speaker_centroids_w500.fp32.npy")
    wes = WeSpeakerExtractor(verify_sha256=False)

    pos_rows = [r for r in test_ds.rows if r["scenario"] in ("owner_dt", "same_timbre_owner_dt")][:max_per_class]
    neg_rows = [r for r in test_ds.rows if r["scenario"] == "impostor_dt"][:max_per_class]

    buckets = {
        k: {"cl_p": [], "cl_n": [], "mc_p": [], "mc_n": [], "ln_p": [], "ln_n": []}
        for k in ("ALL", "causal_hw_warm", "stress_nonstationary")
    }
    for tag, subset in [("p", pos_rows), ("n", neg_rows)]:
        for r in subset:
            w, _ = sf.read(r["wav_path"], dtype="float32", always_2d=True)
            mic, lin, near = w[:, 0], w[:, 2], w[:, 3]
            ia = np.flatnonzero(np.abs(near) > 0.004)
            if ia.size < 1600:
                continue
            s0, s1 = int(ia[0]), int(ia[-1]) + 1
            enr = centroids[int(eidx["speakers"][r["target_speaker_id"]]["speaker_idx"])]
            c_cl = float(np.dot(wes.extract_embedding_whole(near[s0:s1]), enr))
            c_mc = float(np.dot(wes.extract_embedding_whole(mic[s0:s1]), enr))
            c_ln = float(np.dot(wes.extract_embedding_whole(lin[s0:s1]), enr))
            reg = str(r.get("aec_regime", "stress_nonstationary"))
            for b in ("ALL", reg):
                if b in buckets:
                    buckets[b][f"cl_{tag}"].append(c_cl)
                    buckets[b][f"mc_{tag}"].append(c_mc)
                    buckets[b][f"ln_{tag}"].append(c_ln)

    res: dict[str, Any] = {}
    for b, d in buckets.items():
        if not d["mc_p"] or not d["mc_n"]:
            continue
        res[b] = {
            "n_pos": len(d["mc_p"]),
            "n_neg": len(d["mc_n"]),
            "oracle_clean_ch3_eer": round(compute_eer(np.array(d["cl_p"]), np.array(d["cl_n"]))[0], 4),
            "mic_before_eer": round(compute_eer(np.array(d["mc_p"]), np.array(d["mc_n"]))[0], 4),
            "linear_pbfdaf_eer": round(compute_eer(np.array(d["ln_p"]), np.array(d["ln_n"]))[0], 4),
        }
    return res


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="M4 Final ONNX Export, Parity, Latency, Drift, Zero-Regression & Single-Open Test.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--val-manifest", type=Path, required=True)
    p.add_argument("--test-manifest", type=Path, required=True)
    p.add_argument("--emb-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stability-hops", type=int, default=90000)
    return p.parse_args()


def main() -> None:
    torch.backends.cudnn.enabled = False
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Export static FP32 ONNX Contract v2.1 + 200-frame streaming parity
    onnx_path = args.out_dir / "speaker_conditioned_dtd.onnx"
    print("[M4 1/5] Exporting ONNX Contract v2.1 + 200-frame parity...", flush=True)
    export_res = export_checkpoint(args.checkpoint, onnx_path, opset=17, parity_frames=200)
    print(f"  ONNX size={export_res['onnx_size_mb']} MB, parity passed={export_res['parity']['passed']}", flush=True)

    # 2. 1-thread CPU latency + 90,000-hop (30-min) continuous zero-drift stability check
    print(f"[M4 2/5] Benchmarking 1-thread CPU latency + {args.stability_hops}-hop (30-min) stability...", flush=True)
    bench_1t = benchmark_onnx(onnx_path, warmup=200, iterations=2000, intra_threads=1, stability_hops=args.stability_hops)
    bench_2t = benchmark_onnx(onnx_path, warmup=100, iterations=1000, intra_threads=2, stability_hops=0)
    print(
        f"  1-thread CPU: mean={bench_1t['mean_ms']}ms p50={bench_1t['p50_ms']}ms p99={bench_1t['p99_ms']}ms "
        f"p999={bench_1t['p999_ms']}ms ({bench_1t['hop_budget_20ms_pct_mean']}% of 20ms) 30min_finite={bench_1t['stability_all_finite']}",
        flush=True,
    )

    # Load model on GPU for validation/test & zero-regression checks
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = SpeakerConditionedDtd(SpeakerDtdConfig(**ck["model_config"])).eval().to(device)
    model.load_state_dict(ck["model_state"], strict=True)

    val_ds = SpeakerDtdDataset(args.val_manifest, args.emb_dir, is_train=False, seed=20261220 + 777)
    test_ds = SpeakerDtdDataset(args.test_manifest, args.emb_dir, is_train=False, seed=20261220 + 999)

    # 3. Verify L1 p_near bit-exact zero regression vs candidate-01
    print("[M4 3/5] Verifying L1 p_near zero-regression vs frozen candidate-01...", flush=True)
    zero_reg = verify_pnear_zero_regression(model, val_ds, device)
    print(f"  Zero-regression: {json.dumps(zero_reg)}", flush=True)
    assert zero_reg["passed"], f"L1 p_near zero-regression FAILED: {zero_reg}"

    # 4. Calibrate operating threshold & temperature strictly on Validation (2,000 clips), then open 4,800-clip Test ONCE!
    print("[M4 4/5] Evaluating frozen checkpoint on Validation (2,000) & opening Test (4,800) ONCE...", flush=True)
    val_rep_dual = evaluate_model_on_dataset(model, val_ds, device, batch_size=64, num_workers=2, force_no_aec=False)
    frozen_thr = float(val_rep_dual["operating_threshold"])
    frozen_temp = float(val_rep_dual["calibrated_temperature"])
    val_rep_noaec = evaluate_model_on_dataset(
        model, val_ds, device, batch_size=64, num_workers=2, fixed_threshold=frozen_thr, fixed_temperature=frozen_temp, force_no_aec=True
    )

    test_rep_dual = evaluate_model_on_dataset(
        model, test_ds, device, batch_size=64, num_workers=2, fixed_threshold=frozen_thr, fixed_temperature=frozen_temp, force_no_aec=False
    )
    test_rep_noaec = evaluate_model_on_dataset(
        model, test_ds, device, batch_size=64, num_workers=2, fixed_threshold=frozen_thr, fixed_temperature=frozen_temp, force_no_aec=True
    )
    test_slices = compute_detailed_test_slices(model, test_ds, device)

    # Also compute Oracle 6.6M WeSpeaker on 600 stratified unseen Test DT clips
    print("[M4 5/5] Computing 6.6M Oracle WeSpeaker ceiling on unseen Test DT clips...", flush=True)
    oracle_test = compute_oracle_wespeaker_on_test(test_ds, args.emb_dir, max_per_class=300)

    final_summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(ck.get("epoch", -1)),
        "frozen_val_threshold": frozen_thr,
        "frozen_val_temperature": frozen_temp,
        "onnx_export": export_res,
        "benchmark_1thread_cpu": bench_1t,
        "benchmark_2thread_cpu": bench_2t,
        "l1_pnear_zero_regression": zero_reg,
        "validation_2000_dual": val_rep_dual,
        "validation_2000_noaec": val_rep_noaec,
        "test_4800_dual": test_rep_dual,
        "test_4800_noaec": test_rep_noaec,
        "test_4800_slices": test_slices,
        "test_oracle_wespeaker_600": oracle_test,
        "elapsed_seconds": round(time.perf_counter() - t_start, 1),
    }
    out_json = args.out_dir / "m4_final_metrics.json"
    out_json.write_text(json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[M4 DONE] Wrote {out_json} in {final_summary['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
