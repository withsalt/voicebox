from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import threading
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter, resample_poly

from wespeaker_extractor import (
    DEFAULT_WESPEAKER_MODEL,
    SAMPLE_RATE,
    WeSpeakerExtractor,
    build_clean_speaker_centroid,
)

_TLS = threading.local()
_HPF_B, _HPF_A = butter(2, 140.0 / (SAMPLE_RATE * 0.5), btype="highpass")


def _get_thread_extractor(model_path: str, intra_threads: int) -> WeSpeakerExtractor:
    ext = getattr(_TLS, "extractor", None)
    if ext is None:
        ext = WeSpeakerExtractor(model_path=model_path, verify_sha256=False, intra_op_threads=intra_threads)
        _TLS.extractor = ext
    return ext


def _read_segment_16k(path: str, start_s: float, end_s: float, max_seconds: float = 4.0) -> np.ndarray | None:
    try:
        info = sf.info(path)
        sr = info.samplerate
        if sr <= 0:
            return None
        if end_s > start_s >= 0.0:
            start_f = int(round(start_s * sr))
            stop_f = min(info.frames, int(round(end_s * sr)))
        else:
            start_f = 0
            stop_f = min(info.frames, int(round(max_seconds * sr)))
        if stop_f - start_f < int(0.5 * sr):
            return None
        if stop_f - start_f > int(max_seconds * sr):
            stop_f = start_f + int(max_seconds * sr)
        wav, _ = sf.read(path, start=start_f, stop=stop_f, dtype="float32", always_2d=False)
    except Exception:
        return None
    if wav.ndim > 1:
        wav = wav[:, 0]
    if sr != SAMPLE_RATE:
        g = math.gcd(int(sr), SAMPLE_RATE)
        wav = resample_poly(wav, SAMPLE_RATE // g, int(sr) // g).astype(np.float32)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.size < 8000 or not np.all(np.isfinite(wav)):
        return None
    rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
    if rms < 1e-4:
        return None
    return wav


def _perturb_enrollment_audio(wav: np.ndarray, seed: int) -> np.ndarray:
    """Simulate mild post-AEC/HPF/noise/echo-residue enrollment domain shift."""
    rng = np.random.default_rng(seed)
    assert _HPF_B is not None and _HPF_A is not None
    x = lfilter(_HPF_B, _HPF_A, wav).astype(np.float32)
    # Mild additive noise (12 to 24 dB SNR) + subtle gain scale
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2))) + 1e-6
    snr_db = float(rng.uniform(12.0, 24.0))
    noise_rms = rms / (10.0 ** (snr_db / 20.0))
    noise = rng.normal(0.0, noise_rms, size=x.shape).astype(np.float32)
    # Subtle short room reflection (10-35 ms tap)
    delay = int(rng.integers(160, 560))
    refl = float(rng.uniform(0.08, 0.22))
    out = x + noise
    if delay < out.size:
        out[delay:] += refl * x[:-delay]
    gain = float(10.0 ** (rng.uniform(-4.0, 4.0) / 20.0))
    return np.clip(out * gain, -0.99, 0.99).astype(np.float32)


def _process_speaker_batch(
    batch_items: list[tuple[str, list[dict[str, Any]], int, bool]],
    model_path: str,
    intra_threads: int,
) -> list[tuple[str, list[str], np.ndarray, np.ndarray, np.ndarray]]:
    ext = _get_thread_extractor(model_path, intra_threads)
    results: list[tuple[str, list[str], np.ndarray, np.ndarray, np.ndarray]] = []

    for spk_id, utts, max_utts, compute_aug in batch_items:
        # Prioritize preferred enrollment utterances first, then evenly stride across available utterances
        preferred = [u for u in utts if u.get("prefer_enroll", True)]
        others = [u for u in utts if not u.get("prefer_enroll", True)]
        ordered = preferred + others
        if len(ordered) > max_utts * 2:
            # Deterministic even stride to maximize session/genre diversity
            idx = np.linspace(0, len(ordered) - 1, max_utts * 2, dtype=int)
            ordered = [ordered[i] for i in idx]

        kept_ids: list[str] = []
        w500_list: list[np.ndarray] = []
        whole_list: list[np.ndarray] = []
        aug_list: list[np.ndarray] = []

        for u_idx, u in enumerate(ordered):
            if len(kept_ids) >= max_utts:
                break
            wav = _read_segment_16k(u["path"], float(u.get("start_s", 0.0)), float(u.get("end_s", -1.0)), max_seconds=4.0)
            if wav is None:
                continue
            try:
                e_w500, _ = ext.extract_segment_embedding_w500(wav, window_ms=500, hop_ms=200)
                e_whole = ext.extract_embedding_whole(wav)
                # Compute domain-perturbed w500 view on half the utterances (2.5s cap matching C# SegmentSpeech)
                # to cut CPU extraction time ~2x while preserving rich HPF/noise/reflection enrollment views.
                if compute_aug and (u_idx % 2 == 0):
                    aug_wav = _perturb_enrollment_audio(wav[: int(2.5 * SAMPLE_RATE)], seed=(hash((spk_id, u_idx)) & 0xFFFFFFFF))
                    e_aug, _ = ext.extract_segment_embedding_w500(aug_wav, window_ms=500, hop_ms=200)
                else:
                    e_aug = e_w500
            except Exception:
                continue
            kept_ids.append(str(u["utt_id"]))
            w500_list.append(e_w500)
            whole_list.append(e_whole)
            aug_list.append(e_aug)

        if kept_ids:
            results.append(
                (
                    spk_id,
                    kept_ids,
                    np.stack(w500_list, axis=0).astype(np.float32),
                    np.stack(whole_list, axis=0).astype(np.float32),
                    np.stack(aug_list, axis=0).astype(np.float32),
                )
            )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract production-aligned 500ms WeSpeaker embeddings and hard-impostor index.")
    parser.add_argument("--catalog", type=Path, required=True, help="Path to speaker_catalog.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write embedding .npy files & index")
    parser.add_argument("--model", type=Path, default=DEFAULT_WESPEAKER_MODEL)
    parser.add_argument("--max-utts-per-speaker", type=int, default=40)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--intra-threads", type=int, default=2)
    parser.add_argument("--min-clean-utts", type=int, default=3)
    parser.add_argument("--outlier-cosine", type=float, default=0.45)
    parser.add_argument("--no-aug", action="store_true")
    return parser.parse_args()


def main() -> None:
    t0 = time.perf_counter()
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Verify model SHA once in main process
    _ = WeSpeakerExtractor(model_path=args.model, verify_sha256=True, intra_op_threads=1)

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    speakers: dict[str, dict[str, Any]] = catalog["speakers"]
    spk_keys = sorted(speakers.keys())

    # Chunk speakers into batches for load-balanced multiprocessing
    chunk_size = max(1, min(16, len(spk_keys) // max(1, args.workers * 4) + 1))
    batches = []
    for i in range(0, len(spk_keys), chunk_size):
        chunk = [
            (k, speakers[k]["utterances"], args.max_utts_per_speaker, not args.no_aug)
            for k in spk_keys[i : i + chunk_size]
        ]
        batches.append(chunk)

    raw_results: dict[str, tuple[list[str], np.ndarray, np.ndarray, np.ndarray]] = {}
    done_spks = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_process_speaker_batch, b, str(args.model), args.intra_threads) for b in batches]
        for fut in as_completed(futures):
            for spk_id, utt_ids, w500, whole, aug in fut.result():
                raw_results[spk_id] = (utt_ids, w500, whole, aug)
                done_spks += 1
            if done_spks % 200 < chunk_size or done_spks == len(spk_keys):
                print(f"[extract_embeddings] {done_spks}/{len(spk_keys)} speakers ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Outlier filtering and contiguous zero-copy array assembly
    all_w500: list[np.ndarray] = []
    all_whole: list[np.ndarray] = []
    all_aug: list[np.ndarray] = []
    all_centroids: list[np.ndarray] = []

    kept_speakers: list[str] = []
    spk_meta: dict[str, dict[str, Any]] = {}
    cursor = 0
    total_raw_utts = 0
    total_dropped_outliers = 0
    dropped_speakers = 0

    for spk_id in spk_keys:
        if spk_id not in raw_results:
            dropped_speakers += 1
            continue
        utt_ids, w500, whole, aug = raw_results[spk_id]
        total_raw_utts += len(utt_ids)
        centroid, keep_mask = build_clean_speaker_centroid(w500, min_cosine_to_medoid=args.outlier_cosine)
        n_keep = int(np.sum(keep_mask))
        total_dropped_outliers += len(utt_ids) - n_keep
        if n_keep < args.min_clean_utts:
            dropped_speakers += 1
            continue

        kept_utt_ids = [uid for uid, flag in zip(utt_ids, keep_mask) if flag]
        all_w500.append(w500[keep_mask].astype(np.float16))
        all_whole.append(whole[keep_mask].astype(np.float16))
        all_aug.append(aug[keep_mask].astype(np.float16))
        all_centroids.append(centroid.astype(np.float32))

        info = speakers[spk_id]
        spk_idx = len(kept_speakers)
        kept_speakers.append(spk_id)
        spk_meta[spk_id] = {
            "speaker_idx": spk_idx,
            "split": info["split"],
            "corpus": info["corpus"],
            "gender": info["gender"],
            "partners": list(info.get("partners", [])),
            "emb_slice": [cursor, cursor + n_keep],
            "utt_ids": kept_utt_ids,
            "outlier_dropped": len(utt_ids) - n_keep,
        }
        cursor += n_keep

    emb_w500_arr = np.concatenate(all_w500, axis=0)
    emb_whole_arr = np.concatenate(all_whole, axis=0)
    emb_aug_arr = np.concatenate(all_aug, axis=0)
    centroids_arr = np.stack(all_centroids, axis=0)

    # Filter partners to kept speakers only & build strict same-split 4-class hard impostor index
    kept_set = set(kept_speakers)
    by_split: dict[str, list[str]] = defaultdict(list)
    short_word_by_split: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))

    for spk_id in kept_speakers:
        m = spk_meta[spk_id]
        m["partners"] = [p for p in m["partners"] if p in kept_set and spk_meta[p]["split"] == m["split"]]
        by_split[m["split"]].append(spk_id)
        for su in speakers[spk_id].get("short_utterances", []):
            txt = str(su.get("text", "")).strip()
            if txt and spk_id not in short_word_by_split[m["split"]][txt]:
                short_word_by_split[m["split"]][txt].append(spk_id)

    for split, split_spks in by_split.items():
        idxs = np.array([spk_meta[s]["speaker_idx"] for s in split_spks], dtype=np.int64)
        c_mat = centroids_arr[idxs]  # [M, 256] L2-normalized
        sim_mat = c_mat @ c_mat.T
        np.fill_diagonal(sim_mat, -2.0)

        for local_i, spk_id in enumerate(split_spks):
            order = np.argsort(-sim_mat[local_i])
            top32 = [split_spks[j] for j in order[:32]]
            # Same-corpus + same-gender (when known) hard neighbors
            corpus_i = spk_meta[spk_id]["corpus"]
            gender_i = spk_meta[spk_id]["gender"]
            same_cg = []
            for j in order:
                cand = split_spks[j]
                if spk_meta[cand]["corpus"] != corpus_i:
                    continue
                if gender_i != "U" and spk_meta[cand]["gender"] not in (gender_i, "U"):
                    continue
                same_cg.append(cand)
                if len(same_cg) >= 16:
                    break
            # Cross-split safety assertion
            for cand in top32 + same_cg + spk_meta[spk_id]["partners"]:
                if spk_meta[cand]["split"] != split:
                    raise AssertionError(f"Cross-split impostor leak: {spk_id} ({split}) -> {cand}")
            spk_meta[spk_id]["top32_hard"] = top32
            spk_meta[spk_id]["same_corpus_hard"] = same_cg

    np.save(args.out_dir / "embeddings_w500.fp16.npy", emb_w500_arr)
    np.save(args.out_dir / "embeddings_whole.fp16.npy", emb_whole_arr)
    np.save(args.out_dir / "embeddings_aug.fp16.npy", emb_aug_arr)
    np.save(args.out_dir / "speaker_centroids_w500.fp32.npy", centroids_arr)

    index_payload = {
        "enrollment_window_ms": 500,
        "enrollment_hop_ms": 200,
        "outlier_cosine_threshold": args.outlier_cosine,
        "total_speakers": len(kept_speakers),
        "total_embeddings": int(emb_w500_arr.shape[0]),
        "speaker_ids": kept_speakers,
        "speakers": spk_meta,
        "short_word_speakers_by_split": {sp: dict(words) for sp, words in short_word_by_split.items()},
    }
    (args.out_dir / "embedding_index.json").write_text(json.dumps(index_payload, ensure_ascii=False), encoding="utf-8")

    summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "kept_speakers": len(kept_speakers),
        "dropped_speakers": dropped_speakers,
        "total_raw_utts": total_raw_utts,
        "kept_embeddings": int(emb_w500_arr.shape[0]),
        "dropped_outliers": total_dropped_outliers,
        "outlier_drop_rate": round(total_dropped_outliers / max(1, total_raw_utts), 4),
        "speakers_per_split": {sp: len(v) for sp, v in sorted(by_split.items())},
        "files": {
            "embeddings_w500": str(args.out_dir / "embeddings_w500.fp16.npy"),
            "embeddings_whole": str(args.out_dir / "embeddings_whole.fp16.npy"),
            "embeddings_aug": str(args.out_dir / "embeddings_aug.fp16.npy"),
            "speaker_centroids_w500": str(args.out_dir / "speaker_centroids_w500.fp32.npy"),
        },
    }
    (args.out_dir / "embedding_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
