from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, lfilter, resample_poly

SAMPLE_RATE = 16000
FRAME_LENGTH = 640
HOP_LENGTH = 320
SEQUENCE_SECONDS = 8
SEQUENCE_SAMPLES = SAMPLE_RATE * SEQUENCE_SECONDS  # 128000
TOTAL_HOPS = SEQUENCE_SAMPLES // HOP_LENGTH  # 400
NUM_FRAMES = (SEQUENCE_SAMPLES - FRAME_LENGTH) // HOP_LENGTH + 1  # 399

_HPF_B, _HPF_A = butter(2, 140.0 / (SAMPLE_RATE * 0.5), btype="highpass")
_RIR_CACHE: dict[str, np.ndarray] = {}


def read_rir_cached(path: str | Path) -> np.ndarray:
    key = str(path)
    cached = _RIR_CACHE.get(key)
    if cached is not None:
        return cached
    wav = read_audio_16k(key, max_seconds=2.0)
    if len(_RIR_CACHE) < 320:
        _RIR_CACHE[key] = wav
    return wav


def sanitize(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def active_rms(samples: np.ndarray) -> float:
    x = np.asarray(samples, dtype=np.float64)
    if x.size == 0:
        return 0.0
    n_hops = x.size // HOP_LENGTH
    if n_hops == 0:
        return float(np.sqrt(np.mean(x * x)))
    frames = x[: n_hops * HOP_LENGTH].reshape(n_hops, HOP_LENGTH)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak <= 1e-6:
        return 0.0
    active = rms[rms >= max(1e-4, peak * 0.1)]
    if active.size == 0:
        return peak
    return float(np.sqrt(np.mean(active * active)))


def scale_to_rms(samples: np.ndarray, target_rms: float) -> np.ndarray:
    cur = active_rms(samples)
    if cur <= 1e-7:
        return np.zeros_like(samples, dtype=np.float32)
    return (samples * (target_rms / cur)).astype(np.float32)


def read_audio_16k(path: str | Path, start_s: float = 0.0, end_s: float = -1.0, max_seconds: float = 12.0) -> np.ndarray:
    p = str(path)
    info = sf.info(p)
    sr = int(info.samplerate)
    if end_s > start_s >= 0.0:
        start_f = max(0, int(round(start_s * sr)))
        stop_f = min(info.frames, int(round(end_s * sr)))
    else:
        start_f = 0
        stop_f = min(info.frames, int(round(max_seconds * sr)))
    if stop_f <= start_f:
        return np.zeros(HOP_LENGTH, dtype=np.float32)
    wav, _ = sf.read(p, start=start_f, stop=stop_f, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav[:, 0]
    if sr != SAMPLE_RATE:
        g = math.gcd(sr, SAMPLE_RATE)
        wav = resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return sanitize(wav)


def trim_speech(samples: np.ndarray, margin_s: float = 0.05) -> np.ndarray:
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak <= 1e-5:
        return samples
    thr = max(1e-4, peak * 0.03)
    idx = np.flatnonzero(np.abs(samples) >= thr)
    if idx.size == 0:
        return samples
    margin = int(round(margin_s * SAMPLE_RATE))
    s = max(0, int(idx[0]) - margin)
    e = min(samples.size, int(idx[-1]) + margin + 1)
    return samples[s:e]


def shift_samples(samples: np.ndarray, amount: int) -> np.ndarray:
    if amount == 0:
        return samples.copy()
    out = np.zeros_like(samples, dtype=np.float32)
    n = samples.size
    if abs(amount) >= n:
        return out
    if amount > 0:
        out[amount:] = samples[:-amount]
    else:
        out[:amount] = samples[-amount:]
    return out


def place_at(samples: np.ndarray, length: int, start: int) -> np.ndarray:
    out = np.zeros(length, dtype=np.float32)
    if start >= length or samples.size == 0:
        return out
    src_s = max(0, -start)
    dst_s = max(0, start)
    cnt = min(samples.size - src_s, length - dst_s)
    if cnt > 0:
        out[dst_s : dst_s + cnt] = samples[src_s : src_s + cnt]
    return out


def crop_or_place(samples: np.ndarray, length: int, rng: random.Random, *, random_place: bool) -> np.ndarray:
    if samples.size >= length:
        max_start = samples.size - length
        start = rng.randint(0, max_start) if max_start > 0 else 0
        return samples[start : start + length].copy()
    if random_place and length > samples.size:
        start = rng.randint(0, length - samples.size)
        return place_at(samples, length, start)
    return np.pad(samples, (0, length - samples.size)).astype(np.float32)


def convolve_rir(dry: np.ndarray, rir: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (full_propagated, early_only_propagated) normalized to peak-aligned RIR energy."""
    if rir.size == 0:
        return dry.copy(), dry.copy()
    norm = float(np.sqrt(np.sum(rir.astype(np.float64) ** 2)))
    if norm <= 1e-8:
        return dry.copy(), dry.copy()
    h = (rir / norm).astype(np.float32)
    peak_idx = int(np.argmax(np.abs(h)))
    # Truncate full RIR to <= 0.6s after peak and early RIR to 50ms after peak (for clean onset/offset labeling!)
    full_h = h[: min(h.size, peak_idx + int(0.6 * SAMPLE_RATE))]
    early_h = h[: min(h.size, peak_idx + int(0.05 * SAMPLE_RATE))]
    full_prop = fftconvolve(dry, full_h, mode="full")[: dry.size].astype(np.float32)
    early_prop = fftconvolve(dry, early_h, mode="full")[: dry.size].astype(np.float32)
    return full_prop, early_prop


def segment_hop_activity(early_segment: np.ndarray, *, is_short: bool) -> np.ndarray:
    """Per-utterance active-RMS 20ms hop activity mask [TOTAL_HOPS], immune to 8s global max & RIR tails."""
    frames = early_segment[: TOTAL_HOPS * HOP_LENGTH].reshape(TOTAL_HOPS, HOP_LENGTH)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    seg_rms = active_rms(early_segment)
    if seg_rms <= 1e-6:
        return np.zeros(TOTAL_HOPS, dtype=bool)
    thr = max(0.0005, seg_rms * 0.08)
    active = rms >= thr
    max_gap = 1 if is_short else 3  # 20ms hangover for <=600ms short words, 60ms for normal utterances
    idx = np.flatnonzero(active)
    for left, right in zip(idx[:-1], idx[1:]):
        if 0 < int(right - left - 1) <= max_gap:
            active[left + 1 : right] = True
    return active


def encode_rle(mask: np.ndarray) -> list[list[int]]:
    """Run-length encode boolean array [T] as list of [start, stop_exclusive] true spans."""
    arr = np.asarray(mask, dtype=bool)
    if not np.any(arr):
        return []
    padded = np.concatenate(([False], arr, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    stops = np.flatnonzero(diff == -1)
    return [[int(s), int(e)] for s, e in zip(starts, stops)]


def decode_rle(spans: list[list[int]], length: int = NUM_FRAMES) -> np.ndarray:
    out = np.zeros(length, dtype=np.float32)
    for s, e in spans:
        out[max(0, s) : min(length, e)] = 1.0
    return out


# ---------------- Acoustic degradations (independent port of v7 + Soft-Ducking) ----------------


def apply_random_bandwidth(x: np.ndarray, rng: random.Random) -> np.ndarray:
    low_hz = rng.uniform(60.0, 260.0)
    high_hz = rng.uniform(3200.0, 7600.0)
    b, a = butter(2, [low_hz / 8000.0, high_hz / 8000.0], btype="bandpass")
    return sanitize(lfilter(b, a, x))


def apply_memory_nonlinearity(x: np.ndarray, rng: random.Random) -> np.ndarray:
    drive = rng.uniform(1.2, 3.8)
    y = np.tanh(drive * x) / math.tanh(drive)
    if rng.random() < 0.5:
        asym = rng.uniform(0.05, 0.25)
        y = y + asym * (y * y)
    return sanitize(y)


def apply_compressor(x: np.ndarray, rng: random.Random) -> np.ndarray:
    thr = rng.uniform(0.08, 0.35)
    ratio = rng.uniform(2.0, 6.0)
    mag = np.abs(x)
    over = np.maximum(mag - thr, 0.0)
    gain = np.where(mag > thr, (thr + over / ratio) / np.maximum(mag, 1e-6), 1.0)
    return (x * gain).astype(np.float32)


def apply_quantization(x: np.ndarray, bits: int) -> np.ndarray:
    levels = float(1 << (bits - 1))
    return (np.round(np.clip(x, -1.0, 1.0) * levels) / levels).astype(np.float32)


def apply_smooth_gain_change(x: np.ndarray, rng: random.Random) -> np.ndarray:
    knots = rng.randint(2, 5)
    gains = [10.0 ** (rng.uniform(-6.0, 6.0) / 20.0) for _ in range(knots)]
    env = np.interp(np.linspace(0.0, 1.0, x.size), np.linspace(0.0, 1.0, knots), gains).astype(np.float32)
    return (x * env).astype(np.float32)


def apply_clock_drift(x: np.ndarray, ppm: float) -> np.ndarray:
    if abs(ppm) < 1.0 or x.size < 2:
        return x.copy()
    rate = 1.0 + ppm * 1e-6
    pos = np.arange(x.size, dtype=np.float64) * rate
    return np.interp(pos, np.arange(x.size, dtype=np.float64), x, left=0.0, right=0.0).astype(np.float32)


def apply_fractional_shift(x: np.ndarray, shift: float) -> np.ndarray:
    pos = np.arange(x.size, dtype=np.float64) - shift
    return np.interp(pos, np.arange(x.size, dtype=np.float64), x, left=0.0, right=0.0).astype(np.float32)


def apply_alignment_drift(x: np.ndarray, rng: random.Random, max_ms: float = 60.0) -> tuple[np.ndarray, float]:
    knots = rng.randint(2, 4)
    span = max_ms * SAMPLE_RATE / 1000.0
    offsets = np.array([rng.uniform(-span, span) for _ in range(knots)], dtype=np.float64)
    knot_pos = np.linspace(0.0, float(x.size - 1), knots)
    pos = np.arange(x.size, dtype=np.float64)
    traj = np.interp(pos, knot_pos, offsets)
    drifted = np.interp(pos - traj, pos, x, left=0.0, right=0.0).astype(np.float32)
    return drifted, float(np.max(np.abs(traj)) * 1000.0 / SAMPLE_RATE)


def apply_reference_dropout(render: np.ndarray, rng: random.Random) -> np.ndarray:
    out = render.copy()
    n_drops = rng.randint(1, 3)
    for _ in range(n_drops):
        dur = rng.randint(HOP_LENGTH, int(0.45 * SAMPLE_RATE))
        start = rng.randint(0, max(0, out.size - dur))
        out[start : start + dur] = 0.0
    return out


def apply_soft_ducking_ramp(
    render: np.ndarray,
    echo: np.ndarray,
    onset_sample: int,
    end_sample: int,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Simulate real PlaybackDuckingPolicy speculative soft-ducking: 15ms ramp drop on render+echo simultaneously."""
    duck_db = rng.uniform(-16.0, -6.0)
    duck_gain = float(10.0 ** (duck_db / 20.0))
    ramp = int(0.015 * SAMPLE_RATE)  # 15 ms ramp
    delay = rng.randint(int(0.06 * SAMPLE_RATE), int(0.24 * SAMPLE_RATE))
    d_start = min(render.size - 1, max(0, onset_sample + delay))
    d_end = min(render.size - 1, max(d_start + int(0.3 * SAMPLE_RATE), end_sample + int(0.2 * SAMPLE_RATE)))

    env = np.ones(render.size, dtype=np.float32)
    r_in_end = min(render.size, d_start + ramp)
    if r_in_end > d_start:
        env[d_start:r_in_end] = np.linspace(1.0, duck_gain, r_in_end - d_start, dtype=np.float32)
    env[r_in_end:d_end] = duck_gain
    r_out_end = min(render.size, d_end + ramp)
    if r_out_end > d_end:
        env[d_end:r_out_end] = np.linspace(duck_gain, 1.0, r_out_end - d_end, dtype=np.float32)
    return (render * env).astype(np.float32), (echo * env).astype(np.float32), round(duck_db, 2)


def apply_device_profile(mic: np.ndarray, rng: random.Random) -> tuple[np.ndarray, str]:
    roll = rng.random()
    if roll < 0.30:
        profile = "mobile_resampled"
        mid_sr = rng.choice((8000, 12000))
        y = resample_poly(mic, mid_sr, SAMPLE_RATE).astype(np.float32)
        y = resample_poly(y, SAMPLE_RATE, mid_sr).astype(np.float32)
        y = crop_or_place(y, SEQUENCE_SAMPLES, rng, random_place=False)
        y = apply_compressor(y, rng)
        y = apply_quantization(y, rng.randint(10, 15))
        return y, profile
    if roll < 0.55:
        profile = "usb_agc"
        y = apply_smooth_gain_change(mic, rng)
        y = apply_compressor(y, rng)
        return y, profile
    profile = "desktop_fullband"
    y = apply_random_bandwidth(mic, rng) if rng.random() < 0.40 else mic.copy()
    return y, profile


@dataclass
class SynthesisPools:
    split: str
    speakers: dict[str, dict[str, Any]]
    emb_meta: dict[str, dict[str, Any]]
    split_speakers: list[str]
    short_word_speakers: dict[str, list[str]]
    ramc_speakers: list[str]
    farend_rows: list[dict[str, Any]]
    noise_rows: list[dict[str, Any]]
    rir_rows: list[dict[str, Any]]
    real_far_rows: list[dict[str, Any]]
    narrow_rows: list[dict[str, Any]]
    fullband_rows: list[dict[str, Any]]
    real_all_rows: list[dict[str, Any]]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_synthesis_pools(
    catalog_path: Path,
    emb_index_path: Path,
    v5_manifests_dir: Path,
    split: str,
) -> SynthesisPools:
    with emb_index_path.open("r", encoding="utf-8") as fh:
        idx = json.load(fh)
    emb_meta_all = idx["speakers"]
    split_set = {s for s, m in emb_meta_all.items() if m["split"] == split}
    with catalog_path.open("r", encoding="utf-8") as fh:
        cat_all = json.load(fh)["speakers"]
    cat = {s: cat_all[s] for s in split_set if s in cat_all}
    del cat_all
    emb_meta = {s: emb_meta_all[s] for s in cat}
    del emb_meta_all
    split_speakers = sorted(cat.keys())
    if not split_speakers:
        raise ValueError(f"No speakers available for split={split}")
    ramc_speakers = [s for s in split_speakers if cat[s]["corpus"] == "magicdata_ramc" and cat[s]["short_utterances"]]
    short_word_speakers = idx.get("short_word_speakers_by_split", {}).get(split, {})

    v5_split = "validation" if split == "validation" else split
    real_rows = load_jsonl(v5_manifests_dir / f"real_{v5_split}.jsonl")
    real_far = [r for r in real_rows if r["mode"] == "far_only"]

    return SynthesisPools(
        split=split,
        speakers=cat,
        emb_meta=emb_meta,
        split_speakers=split_speakers,
        short_word_speakers=short_word_speakers,
        ramc_speakers=ramc_speakers,
        farend_rows=load_jsonl(v5_manifests_dir / f"farend_{v5_split}.jsonl"),
        noise_rows=load_jsonl(v5_manifests_dir / f"noise_{v5_split}.jsonl"),
        rir_rows=load_jsonl(v5_manifests_dir / f"rir_{v5_split}.jsonl"),
        real_far_rows=real_far,
        narrow_rows=load_jsonl(v5_manifests_dir / f"narrow_{v5_split}.jsonl"),
        fullband_rows=load_jsonl(v5_manifests_dir / f"fullband_{v5_split}.jsonl"),
        real_all_rows=real_rows,
    )


def _pick_utterance_audio(
    spk_info: dict[str, Any],
    rng: random.Random,
    *,
    prefer_short: bool,
    exclude_ids: set[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any], bool]:
    excl = exclude_ids or set()
    if prefer_short and spk_info.get("short_utterances"):
        cands = [u for u in spk_info["short_utterances"] if u["utt_id"] not in excl]
        if cands:
            for _ in range(6):
                u = cands[rng.randrange(len(cands))]
                wav = read_audio_16k(u["path"], float(u["start_s"]), float(u["end_s"]), max_seconds=1.5)
                if active_rms(wav) > 1e-4 and wav.size >= int(0.15 * SAMPLE_RATE):
                    return wav, u, True

    cands = [u for u in spk_info["utterances"] if u["utt_id"] not in excl] or spk_info["utterances"]
    for _ in range(8):
        u = cands[rng.randrange(len(cands))]
        wav = trim_speech(read_audio_16k(u["path"], float(u.get("start_s", 0.0)), float(u.get("end_s", -1.0)), max_seconds=8.0))
        if active_rms(wav) > 1e-4 and wav.size >= int(0.35 * SAMPLE_RATE):
            if prefer_short:
                # Slice a 200-550ms active energy burst when speaker has no native MagicData short words
                dur = rng.randint(int(0.20 * SAMPLE_RATE), int(0.55 * SAMPLE_RATE))
                if wav.size > dur:
                    # Pick high-energy center slice
                    s0 = rng.randint(0, wav.size - dur)
                    sl = wav[s0 : s0 + dur].copy()
                    if active_rms(sl) > 1e-4:
                        fade = min(160, sl.size // 4)
                        sl[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                        sl[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
                        return sl, u, True
            return wav, u, False
    # Fallback last resort
    u = cands[0]
    wav = trim_speech(read_audio_16k(u["path"], float(u.get("start_s", 0.0)), float(u.get("end_s", -1.0)), max_seconds=6.0))
    return wav, u, prefer_short


def _pick_impostor(
    pools: SynthesisPools,
    target_spk: str,
    rng: random.Random,
    *,
    hard_prob: float = 0.50,
    prefer_short: bool = False,
    short_word_text: str = "",
) -> tuple[str, str]:
    """Select an impostor strictly from the same split using 4-class hard-negative sampling."""
    meta = pools.emb_meta[target_spk]
    roll = rng.random()
    if roll < hard_prob:
        # 1. MagicData same-session partner (strongest real-world room/channel match!)
        if meta.get("partners") and rng.random() < 0.35:
            cand = rng.choice(meta["partners"])
            if cand != target_spk:
                return cand, "same_session_partner"
        # 2. Same short-word text impostor (prevents phonetic/word shortcuts!)
        if prefer_short and short_word_text and short_word_text in pools.short_word_speakers:
            sw_cands = [s for s in pools.short_word_speakers[short_word_text] if s != target_spk]
            if sw_cands and rng.random() < 0.35:
                return rng.choice(sw_cands), "same_short_word"
        # 3. Same-corpus + same-gender hard neighbor
        if meta.get("same_corpus_hard") and rng.random() < 0.50:
            pool_cg = meta["same_corpus_hard"][:10]
            return rng.choice(pool_cg), "same_corpus_hard"
        # 4. Top-32 centroid neighbor (higher weight on Top-8)
        top32 = meta.get("top32_hard", [])
        if top32:
            top_k = top32[:8] if rng.random() < 0.45 else top32
            return rng.choice(top_k), "top32_centroid_hard"

    # Random same-split impostor (with 50% corpus-matched to avoid easy corpus shortcuts)
    if prefer_short and pools.ramc_speakers and rng.random() < 0.5:
        cands = [s for s in pools.ramc_speakers if s != target_spk]
        if cands:
            return rng.choice(cands), "random_ramc"
    if rng.random() < 0.5:
        same_c = [s for s in pools.split_speakers if s != target_spk and pools.emb_meta[s]["corpus"] == meta["corpus"]]
        if same_c:
            return rng.choice(same_c), "random_same_corpus"
    while True:
        cand = pools.split_speakers[rng.randrange(len(pools.split_speakers))]
        if cand != target_spk:
            return cand, "random_any"


def _place_speaker_segments(
    pools: SynthesisPools,
    spk_id: str,
    rng: random.Random,
    *,
    is_short: bool,
    window_bounds: tuple[int, int] = (int(0.3 * SAMPLE_RATE), SEQUENCE_SAMPLES - int(0.3 * SAMPLE_RATE)),
    exclude_ids: set[str] | None = None,
    fixed_rir: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int], str]:
    """Place 1-3 short words or 1-2 normal utterances for a speaker and compute exact per-segment hop activity."""
    spk_info = pools.speakers[spk_id]
    rir = fixed_rir
    if rir is None:
        rir_row = pools.rir_rows[rng.randrange(len(pools.rir_rows))]
        rir = read_rir_cached(rir_row["path"])

    lo, hi = window_bounds
    span = max(HOP_LENGTH * 4, hi - lo)
    prop_total = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
    act_total = np.zeros(TOTAL_HOPS, dtype=bool)
    used_ids: list[str] = []
    short_onsets: list[int] = []
    short_word_text = ""

    n_segs = rng.randint(1, 3) if is_short else 1
    excl = set(exclude_ids or ())
    cursor = lo + rng.randint(0, max(0, span // (n_segs + 1)))

    for seg_i in range(n_segs):
        if cursor >= hi - int(0.25 * SAMPLE_RATE):
            break
        wav, u, actual_short = _pick_utterance_audio(spk_info, rng, prefer_short=is_short, exclude_ids=excl)
        excl.add(u["utt_id"])
        used_ids.append(u["utt_id"])
        if actual_short and not short_word_text and u.get("text"):
            short_word_text = str(u["text"])

        max_len = min(wav.size, hi - cursor)
        if not actual_short and max_len > int(4.5 * SAMPLE_RATE):
            max_len = rng.randint(int(1.8 * SAMPLE_RATE), min(wav.size, int(4.8 * SAMPLE_RATE), hi - cursor))
        clip = wav[:max_len]
        dry = place_at(clip, SEQUENCE_SAMPLES, cursor)
        # Skip extra RIR convolution if source is already BUT real-room replayed
        if spk_info["corpus"] == "but_replayed":
            full_seg, early_seg = dry, dry
        else:
            full_seg, early_seg = convolve_rir(dry, rir)
        # Normalize each segment to target RMS before summing so short words stay audible
        seg_rms = float(10.0 ** (rng.uniform(-28.0, -18.0) / 20.0))
        cur_rms = active_rms(full_seg)
        if cur_rms > 1e-6:
            scale = seg_rms / cur_rms
            full_seg = (full_seg * scale).astype(np.float32)
            early_seg = (early_seg * scale).astype(np.float32)
        seg_act = segment_hop_activity(early_seg, is_short=actual_short)
        if actual_short and np.any(seg_act):
            onset_hop = int(np.flatnonzero(seg_act)[0])
            # Frame index = hop - 1 (since frame t aligns with hop t + 1)
            onset_frame = max(0, min(NUM_FRAMES - 1, onset_hop - 1))
            short_onsets.append(onset_frame)
        prop_total += full_seg
        act_total |= seg_act
        cursor += clip.size + rng.randint(int(0.5 * SAMPLE_RATE), int(1.6 * SAMPLE_RATE))

    return prop_total, act_total, used_ids, short_onsets, short_word_text


def _build_far_echo(
    pools: SynthesisPools,
    rng: random.Random,
    *,
    same_timbre_spk: str | None = None,
    exclude_ids: set[str] | None = None,
    hard_far: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Build (echo, render) pair with v7 wide offset (<=150ms), drift (<=60ms), moving RIR, nonlinearity, dropout."""
    render_ids: list[str] = []
    use_real_echo = same_timbre_spk is None and bool(pools.real_far_rows) and rng.random() < 0.25

    if use_real_echo:
        row = pools.real_far_rows[rng.randrange(len(pools.real_far_rows))]
        echo_raw = read_audio_16k(row["microphone"], max_seconds=12.0)
        ren_raw = read_audio_16k(row["render"], max_seconds=12.0)
        n = min(echo_raw.size, ren_raw.size)
        if n >= SEQUENCE_SAMPLES:
            st = rng.randint(0, n - SEQUENCE_SAMPLES)
            echo = echo_raw[st : st + SEQUENCE_SAMPLES].copy()
            render = ren_raw[st : st + SEQUENCE_SAMPLES].copy()
        else:
            echo = np.pad(echo_raw[:n], (0, SEQUENCE_SAMPLES - n))
            render = np.pad(ren_raw[:n], (0, SEQUENCE_SAMPLES - n))
        far_type = "aec_real_echo"
    else:
        # Compose 8s far-end render
        render = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
        pos = rng.randint(0, int(0.3 * SAMPLE_RATE))
        excl = set(exclude_ids or ())
        while pos < SEQUENCE_SAMPLES - int(0.4 * SAMPLE_RATE):
            if same_timbre_spk is not None:
                # 65% target_speaker own other utterance, 35% Top-5 closest timbre neighbor
                spk_meta = pools.emb_meta[same_timbre_spk]
                src_spk = same_timbre_spk
                if spk_meta.get("top32_hard") and rng.random() < 0.35:
                    src_spk = rng.choice(spk_meta["top32_hard"][:5])
                wav, u, _ = _pick_utterance_audio(pools.speakers[src_spk], rng, prefer_short=False, exclude_ids=excl)
                excl.add(u["utt_id"])
                render_ids.append(u["utt_id"])
            else:
                row = pools.farend_rows[rng.randrange(len(pools.farend_rows))]
                wav = trim_speech(read_audio_16k(row["path"], max_seconds=8.0))
                render_ids.append(str(row["file_id"]))
            if wav.size < HOP_LENGTH:
                break
            take = min(wav.size, SEQUENCE_SAMPLES - pos)
            render[pos : pos + take] = wav[:take]
            pos += take + rng.randint(int(0.05 * SAMPLE_RATE), int(0.45 * SAMPLE_RATE))

        render = scale_to_rms(render, float(10.0 ** (rng.uniform(-26.0, -14.0) / 20.0)))
        echo_in = apply_clock_drift(render, rng.uniform(-180.0, 180.0))
        if rng.random() < 0.70:
            echo_in = apply_random_bandwidth(echo_in, rng)
        if rng.random() < 0.50 or hard_far:
            echo_in = apply_memory_nonlinearity(echo_in, rng)
        if rng.random() < 0.35 or hard_far:
            echo_in = apply_compressor(echo_in, rng)

        # RIR (25% moving crossfade)
        rir1 = read_rir_cached(pools.rir_rows[rng.randrange(len(pools.rir_rows))]["path"])
        echo_a, _ = convolve_rir(echo_in, rir1)
        if rng.random() < 0.25:
            rir2 = read_rir_cached(pools.rir_rows[rng.randrange(len(pools.rir_rows))]["path"])
            echo_b, _ = convolve_rir(echo_in, rir2)
            chg = rng.randint(SEQUENCE_SAMPLES // 4, (SEQUENCE_SAMPLES * 3) // 4)
            xf = min(10 * HOP_LENGTH, chg, SEQUENCE_SAMPLES - chg)
            s = chg - xf // 2
            echo = echo_a.copy()
            echo[s + xf :] = echo_b[s + xf :]
            blend = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            echo[s : s + xf] = echo_a[s : s + xf] * (1.0 - blend) + echo_b[s : s + xf] * blend
        else:
            echo = echo_a

        phys_delay = rng.randint(0, int(0.25 * SAMPLE_RATE))
        echo = shift_samples(echo, phys_delay)
        render = shift_samples(render, phys_delay)
        far_type = "same_timbre_rir" if same_timbre_spk is not None else "wenet_rir"

    # Wide static alignment offset (v7: 50% log-uniform 1..150ms, else +/-10ms)
    if rng.random() < 0.50:
        mag_ms = math.exp(rng.uniform(math.log(1.0), math.log(150.0)))
        offset_ms = mag_ms if rng.random() < 0.5 else -mag_ms
    else:
        offset_ms = rng.uniform(-10.0, 10.0)
    render = shift_samples(render, int(round(offset_ms * SAMPLE_RATE / 1000.0)))

    # Intra-sequence drift (v7: 35% up to 60ms)
    drift_ms = 0.0
    if rng.random() < 0.35:
        render, drift_ms = apply_alignment_drift(render, rng, max_ms=60.0)
    if hard_far:
        echo = apply_smooth_gain_change(echo, rng)
        if rng.random() < 0.50:
            echo = apply_quantization(echo, rng.randint(7, 14))
        render = apply_fractional_shift(render, rng.uniform(-1.0, 1.0))
    if rng.random() < 0.20:
        render = apply_reference_dropout(render, rng)
    render *= float(10.0 ** (rng.uniform(-10.0, 6.0) / 20.0))

    return echo.astype(np.float32), render.astype(np.float32), render_ids, {
        "far_type": far_type,
        "static_offset_ms": round(offset_ms, 2),
        "drift_peak_ms": round(drift_ms, 2),
    }


def choose_scenario(rng: random.Random) -> str:
    """Exact v2 8-scenario sampling probabilities (sum == 1.00)."""
    r = rng.random()
    if r < 0.24:
        return "owner_dt"
    if r < 0.28:
        return "same_timbre_owner_dt"
    if r < 0.46:
        return "impostor_dt"
    if r < 0.56:
        return "single_talk"
    if r < 0.66:
        return "relay_overlap"
    if r < 0.80:
        return "pure_echo"
    if r < 0.86:
        return "pure_noise"
    return "uncond_aec"


def _synthesize_uncond_aec(pools: SynthesisPools, rng: random.Random) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample strictly split-isolated AEC-Challenge example into uniform 4-channel tensor (has_speaker=0)."""
    roll = rng.random()
    if roll < 0.42:
        row = pools.narrow_rows[rng.randrange(len(pools.narrow_rows))]
        mic = read_audio_16k(row["microphone"], max_seconds=10.0)
        ren = read_audio_16k(row["render"], max_seconds=10.0)
        near = read_audio_16k(row["nearend"], max_seconds=10.0) * float(row.get("nearend_scale", 1.0))
        src_kind = "aec_narrow"
        ser_db = float(row.get("ser_db", 0.0))
    elif roll < 0.70:
        row = pools.fullband_rows[rng.randrange(len(pools.fullband_rows))]
        mic = read_audio_16k(row["microphone"], max_seconds=10.0)
        ren = read_audio_16k(row["render"], max_seconds=10.0)
        near = read_audio_16k(row["nearend"], max_seconds=10.0)
        src_kind = "aec_fullband"
        ser_db = float(row.get("ser_db", 0.0))
    else:
        row = pools.real_all_rows[rng.randrange(len(pools.real_all_rows))]
        mic = read_audio_16k(row["microphone"], max_seconds=10.0)
        ren = read_audio_16k(row["render"], max_seconds=10.0) if row.get("render") else np.zeros_like(mic)
        near = mic.copy() if row["mode"] == "near_only" else np.zeros_like(mic)
        src_kind = f"aec_real_{row['mode']}"
        ser_db = 99.0 if row["mode"] == "near_only" else -99.0

    n = min(mic.size, ren.size, near.size)
    if n >= SEQUENCE_SAMPLES:
        st = rng.randint(0, n - SEQUENCE_SAMPLES)
        mic = mic[st : st + SEQUENCE_SAMPLES].copy()
        ren = ren[st : st + SEQUENCE_SAMPLES].copy()
        near = near[st : st + SEQUENCE_SAMPLES].copy()
    else:
        mic = np.pad(mic[:n], (0, SEQUENCE_SAMPLES - n))
        ren = np.pad(ren[:n], (0, SEQUENCE_SAMPLES - n))
        near = np.pad(near[:n], (0, SEQUENCE_SAMPLES - n))

    near_act = segment_hop_activity(near, is_short=False)
    y_near = near_act[1 : 1 + NUM_FRAMES]
    wav4 = np.column_stack(
        (
            np.clip(sanitize(mic), -1.0, 1.0),
            np.clip(sanitize(ren), -1.0, 1.0),
            np.clip(sanitize(near), -1.0, 1.0),
            np.zeros(SEQUENCE_SAMPLES, dtype=np.float32),
        )
    ).astype(np.float32)

    meta = {
        "scenario": "uncond_aec",
        "sub_scenario": src_kind,
        "has_speaker": 0,
        "mode": "uncond",
        "target_speaker_id": "",
        "impostor_speaker_id": "",
        "impostor_kind": "",
        "target_utterance_ids": [],
        "render_utterance_ids": [],
        "ser_db": round(ser_db, 2),
        "noise_snr_db": 99.0,
        "mic_gain_db": 0.0,
        "ducking_applied": False,
        "duck_db": 0.0,
        "has_short_utterance": False,
        "short_word_text": "",
        "reset_frame": 0,
        "gap_hops": 0,
        "y_near_rle": encode_rle(y_near),
        "y_target_rle": [],
        "overlap_rle": [],
        "ambiguous_overlap_rle": [],
        "short_onset_frames": [],
    }
    return wav4, meta

def synthesize_example(
    pools: SynthesisPools,
    seed: int,
    *,
    forced_scenario: str | None = None,
    forced_short: bool | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize one deterministic 8s 16kHz 4-channel example + complete manifest metadata."""
    rng = random.Random(seed)
    scenario = forced_scenario or choose_scenario(rng)

    if scenario == "uncond_aec":
        return _synthesize_uncond_aec(pools, rng)

    # Pick target speaker (prefer MagicData-RAMC speakers when short utterance requested)
    if forced_short is not None:
        is_short = forced_short
    elif scenario == "owner_dt":
        is_short = rng.random() < 0.35
    elif scenario == "impostor_dt":
        is_short = rng.random() < 0.30
    elif scenario == "single_talk":
        is_short = rng.random() < 0.45
    elif scenario == "same_timbre_owner_dt":
        is_short = rng.random() < 0.25
    else:
        is_short = False

    if is_short and pools.ramc_speakers and rng.random() < 0.70:
        target_spk = pools.ramc_speakers[rng.randrange(len(pools.ramc_speakers))]
    else:
        target_spk = pools.split_speakers[rng.randrange(len(pools.split_speakers))]

    prop_target = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
    prop_impostor = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
    act_target = np.zeros(TOTAL_HOPS, dtype=bool)
    act_impostor = np.zeros(TOTAL_HOPS, dtype=bool)
    target_utt_ids: list[str] = []
    render_utt_ids: list[str] = []
    short_onsets: list[int] = []
    short_word_text = ""
    impostor_spk = ""
    impostor_kind = ""
    sub_scenario = scenario

    # 1. Near-end speech generation
    if scenario in ("owner_dt", "same_timbre_owner_dt"):
        prop_target, act_target, target_utt_ids, short_onsets, short_word_text = _place_speaker_segments(
            pools, target_spk, rng, is_short=is_short
        )
    elif scenario == "impostor_dt":
        # Pick short word hint from target speaker if available to enable same-short-word impostor hard neg
        word_hint = ""
        if is_short and pools.speakers[target_spk].get("short_utterances"):
            word_hint = str(rng.choice(pools.speakers[target_spk]["short_utterances"]).get("text", ""))
        impostor_spk, impostor_kind = _pick_impostor(
            pools, target_spk, rng, hard_prob=0.50, prefer_short=is_short, short_word_text=word_hint
        )
        prop_impostor, act_impostor, _, _, short_word_text = _place_speaker_segments(
            pools, impostor_spk, rng, is_short=is_short
        )
    elif scenario == "single_talk":
        is_owner = rng.random() < 0.50
        sub_scenario = "single_talk_owner" if is_owner else "single_talk_impostor"
        if is_owner:
            prop_target, act_target, target_utt_ids, short_onsets, short_word_text = _place_speaker_segments(
                pools, target_spk, rng, is_short=is_short
            )
        else:
            impostor_spk, impostor_kind = _pick_impostor(pools, target_spk, rng, hard_prob=0.55, prefer_short=is_short)
            prop_impostor, act_impostor, _, _, short_word_text = _place_speaker_segments(
                pools, impostor_spk, rng, is_short=is_short
            )
    elif scenario == "relay_overlap":
        impostor_spk, impostor_kind = _pick_impostor(pools, target_spk, rng, hard_prob=0.55, prefer_short=False)
        owner_first = rng.random() < 0.50
        do_overlap = rng.random() < 0.50
        sub_scenario = "relay_overlap_simultaneous" if do_overlap else "relay_switch"
        if do_overlap:
            b1 = (int(0.4 * SAMPLE_RATE), int(5.4 * SAMPLE_RATE))
            b2 = (int(2.4 * SAMPLE_RATE), int(7.5 * SAMPLE_RATE))
        else:
            b1 = (int(0.4 * SAMPLE_RATE), int(3.7 * SAMPLE_RATE))
            b2 = (int(4.1 * SAMPLE_RATE), int(7.6 * SAMPLE_RATE))
        owner_b, imp_b = (b1, b2) if owner_first else (b2, b1)
        prop_target, act_target, target_utt_ids, short_onsets, short_word_text = _place_speaker_segments(
            pools, target_spk, rng, is_short=False, window_bounds=owner_b
        )
        prop_impostor, act_impostor, _, _, _ = _place_speaker_segments(
            pools, impostor_spk, rng, is_short=False, window_bounds=imp_b
        )
    elif scenario in ("pure_echo", "pure_noise"):
        pass

    prop_nearend = (prop_target + prop_impostor).astype(np.float32)

    # 2. Far-end echo & render generation
    has_far = scenario in ("owner_dt", "same_timbre_owner_dt", "impostor_dt", "pure_echo") or (
        scenario == "relay_overlap" and rng.random() < 0.70
    )
    ser_db = 99.0
    ducking_applied = False
    duck_db = 0.0
    far_meta: dict[str, Any] = {"far_type": "none", "static_offset_ms": 0.0, "drift_peak_ms": 0.0}

    if has_far:
        same_timbre = None
        if scenario == "same_timbre_owner_dt":
            same_timbre = target_spk
        elif scenario == "pure_echo" and rng.random() < 0.35:
            same_timbre = target_spk
            sub_scenario = "pure_echo_same_timbre"
        elif scenario == "pure_echo":
            sub_scenario = "pure_echo_standard"

        hard_far = scenario == "pure_echo" and rng.random() < 0.50
        echo, render, render_utt_ids, far_meta = _build_far_echo(
            pools, rng, same_timbre_spk=same_timbre, exclude_ids=set(target_utt_ids), hard_far=hard_far
        )
        near_rms = active_rms(prop_nearend)
        if near_rms > 1e-5:
            ser_db = rng.uniform(-12.0, 10.0)
            echo_rms = near_rms / (10.0 ** (ser_db / 20.0))
        else:
            ser_db = -99.0
            echo_rms = float(10.0 ** (rng.uniform(-28.0, -12.0) / 20.0))
        echo = scale_to_rms(echo, max(echo_rms, 1e-6))

        # Apply Speculative Soft-Ducking ramp on 25% of double-talk samples
        if near_rms > 1e-5 and rng.random() < 0.25:
            act_any = act_target | act_impostor
            if np.any(act_any):
                idxs = np.flatnonzero(act_any)
                render, echo, duck_db = apply_soft_ducking_ramp(
                    render, echo, int(idxs[0]) * HOP_LENGTH, int(idxs[-1]) * HOP_LENGTH, rng
                )
                ducking_applied = True
    else:
        echo = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
        render = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)

    # 3. Noise addition (always on pure_noise except 20% pure silence; 65% prob on other scenarios)
    noise = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
    noise_snr_db = 99.0
    if scenario == "pure_noise":
        if rng.random() < 0.15:
            sub_scenario = "pure_silence"
            noise = np.random.default_rng(seed ^ 0x9E37).normal(0.0, 1e-4, SEQUENCE_SAMPLES).astype(np.float32)
        else:
            sub_scenario = "pure_non_speech_noise"
            nrow = pools.noise_rows[rng.randrange(len(pools.noise_rows))]
            nwav = read_audio_16k(nrow["path"], max_seconds=10.0)
            noise = crop_or_place(nwav, SEQUENCE_SAMPLES, rng, random_place=False)
            noise = scale_to_rms(noise, float(10.0 ** (rng.uniform(-36.0, -14.0) / 20.0)))
    elif rng.random() < 0.65:
        nrow = pools.noise_rows[rng.randrange(len(pools.noise_rows))]
        nwav = read_audio_16k(nrow["path"], max_seconds=10.0)
        noise = crop_or_place(nwav, SEQUENCE_SAMPLES, rng, random_place=False)
        noise_snr_db = rng.uniform(5.0, 28.0)
        ref_rms = max(active_rms(prop_nearend + echo), 1e-4)
        noise = scale_to_rms(noise, ref_rms / (10.0 ** (noise_snr_db / 20.0)))

    # 4. Microphone mixing + Post-HPF pre-AEC node + device profile + ALIGNED global gain across Ch 0/2/3!
    mic = (prop_nearend + echo + noise).astype(np.float32)
    # Match PortAudioDuplexService CaptureBeforeAec: 140 Hz HPF applied to mic before DTD
    mic = sanitize(lfilter(_HPF_B, _HPF_A, mic))
    mic, device_profile = apply_device_profile(mic, rng)

    mic_gain_db = rng.uniform(-7.0, 7.0)
    mic_gain = float(10.0 ** (mic_gain_db / 20.0))
    mic *= mic_gain
    prop_nearend *= mic_gain
    prop_target *= mic_gain
    prop_impostor *= mic_gain

    # Prevent excessive clipping while keeping Ch 0/2/3 gain-aligned!
    peak_all = float(max(np.max(np.abs(mic)), np.max(np.abs(prop_nearend)), 1e-6))
    if peak_all > 0.96:
        safety_scale = 0.96 / peak_all
        mic *= safety_scale
        prop_nearend *= safety_scale
        prop_target *= safety_scale
        prop_impostor *= safety_scale
        mic_gain_db += 20.0 * math.log10(safety_scale)

    if rng.random() < 0.12:
        lim = rng.uniform(0.30, 0.92)
        mic = np.clip(mic, -lim, lim)

    # Optional cold-start reset gap
    reset_frame = 0
    gap_hops = 0
    if rng.random() < 0.15:
        reset_frame = rng.randint(25, 220)
        gap_hops = rng.randint(1, 5)

    # 5. Compute exact frame labels aligned to newest hop: activity[1 : 1 + NUM_FRAMES]
    act_near = act_target | act_impostor
    act_overlap = act_target & act_impostor

    # Per-hop target dominance on overlapping frames (target power >= impostor power - 3 dB)
    t_pwr = np.mean(prop_target[: TOTAL_HOPS * HOP_LENGTH].reshape(TOTAL_HOPS, HOP_LENGTH).astype(np.float64) ** 2, axis=1)
    i_pwr = np.mean(prop_impostor[: TOTAL_HOPS * HOP_LENGTH].reshape(TOTAL_HOPS, HOP_LENGTH).astype(np.float64) ** 2, axis=1)
    target_dominant = t_pwr >= (i_pwr * 0.5)
    act_ambig_overlap = act_overlap & (~target_dominant)

    y_near = act_near[1 : 1 + NUM_FRAMES]
    y_target = act_target[1 : 1 + NUM_FRAMES]
    overlap_frames = act_overlap[1 : 1 + NUM_FRAMES]
    ambig_overlap_frames = act_ambig_overlap[1 : 1 + NUM_FRAMES]

    wav4 = np.column_stack(
        (
            np.clip(sanitize(mic), -1.0, 1.0),
            np.clip(sanitize(render), -1.0, 1.0),
            np.clip(sanitize(prop_nearend), -1.0, 1.0),
            np.clip(sanitize(prop_target), -1.0, 1.0),
        )
    ).astype(np.float32)

    meta = {
        "scenario": scenario,
        "sub_scenario": sub_scenario,
        "has_speaker": 1,
        "mode": "mixture" if (has_far and np.any(y_near)) else ("far_only" if has_far else ("near_only" if np.any(y_near) else "noise_only")),
        "device_profile": device_profile,
        "target_speaker_id": target_spk,
        "impostor_speaker_id": impostor_spk,
        "impostor_kind": impostor_kind,
        "target_utterance_ids": target_utt_ids,
        "render_utterance_ids": render_utt_ids,
        "ser_db": round(ser_db, 2),
        "noise_snr_db": round(noise_snr_db, 2),
        "mic_gain_db": round(mic_gain_db, 2),
        "ducking_applied": ducking_applied,
        "duck_db": duck_db,
        "far_meta": far_meta,
        "has_short_utterance": bool(is_short and (len(short_onsets) > 0 or scenario in ("impostor_dt", "single_talk"))),
        "short_word_text": short_word_text,
        "reset_frame": reset_frame,
        "gap_hops": gap_hops,
        "y_near_rle": encode_rle(y_near),
        "y_target_rle": encode_rle(y_target),
        "overlap_rle": encode_rle(overlap_frames),
        "ambiguous_overlap_rle": encode_rle(ambig_overlap_frames),
        "short_onset_frames": short_onsets,
    }
    return wav4, meta


def _compose_farend_signal(
    pools: SynthesisPools,
    rng: random.Random,
    length: int,
    *,
    same_timbre_spk: str | None = None,
    exclude_ids: set[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Compose continuous TTS-like far-end speech of arbitrary length (supports warm-up + main clip)."""
    render = np.zeros(length, dtype=np.float32)
    pos = rng.randint(0, int(0.15 * SAMPLE_RATE))
    excl = set(exclude_ids or ())
    render_ids: list[str] = []
    while pos < length - int(0.35 * SAMPLE_RATE):
        if same_timbre_spk is not None:
            spk_meta = pools.emb_meta[same_timbre_spk]
            src_spk = same_timbre_spk
            if spk_meta.get("top32_hard") and rng.random() < 0.35:
                src_spk = rng.choice(spk_meta["top32_hard"][:5])
            wav, u, _ = _pick_utterance_audio(pools.speakers[src_spk], rng, prefer_short=False, exclude_ids=excl)
            excl.add(u["utt_id"])
            render_ids.append(u["utt_id"])
        else:
            row = pools.farend_rows[rng.randrange(len(pools.farend_rows))]
            wav = trim_speech(read_audio_16k(row["path"], max_seconds=8.0))
            render_ids.append(str(row["file_id"]))
        if wav.size < HOP_LENGTH:
            break
        take = min(wav.size, length - pos)
        render[pos : pos + take] = wav[:take]
        pos += take + rng.randint(int(0.05 * SAMPLE_RATE), int(0.35 * SAMPLE_RATE))
    return render, render_ids


def _build_far_echo_causal_hardware(
    pools: SynthesisPools,
    rng: random.Random,
    *,
    same_timbre_spk: str | None = None,
    exclude_ids: set[str] | None = None,
    warmup_samples: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Build physically causal hardware echo path matching real VoiceBox duplex devices + optional AEC3 warm-up.

    Returns (echo_main, render_main, echo_warm, render_warm, render_ids, far_meta).
    """
    total_len = warmup_samples + SEQUENCE_SAMPLES
    render_full, render_ids = _compose_farend_signal(
        pools, rng, total_len, same_timbre_spk=same_timbre_spk, exclude_ids=exclude_ids
    )
    # Realistic VoiceBox TTS digital playback level: -22..-13 dBFS
    render_rms = float(10.0 ** (rng.uniform(-22.0, -13.0) / 20.0))
    render_full = scale_to_rms(render_full, render_rms)
    render_full = np.clip(render_full, -0.95, 0.95).astype(np.float32)

    echo_in = render_full.copy()
    # Realistic hardware clock drift: 70% synced (0 ppm), 30% mild <= 12 ppm
    drift_ppm = 0.0 if rng.random() < 0.70 else rng.uniform(-12.0, 12.0)
    if abs(drift_ppm) > 0.1:
        echo_in = apply_clock_drift(echo_in, drift_ppm)
    # Mild speaker enclosure bandwidth & mild nonlinearity (stays within WebRTC AEC3 linear+residual envelope)
    if rng.random() < 0.60:
        echo_in = apply_random_bandwidth(echo_in, rng)
    if rng.random() < 0.40:
        drive = rng.uniform(1.1, 2.1)
        echo_in = sanitize(np.tanh(drive * echo_in) / math.tanh(drive))

    # Real room impulse response (80% stationary, 20% slow room shift)
    rir1 = read_rir_cached(pools.rir_rows[rng.randrange(len(pools.rir_rows))]["path"])
    echo_a, _ = convolve_rir(echo_in, rir1)
    if rng.random() < 0.20:
        rir2 = read_rir_cached(pools.rir_rows[rng.randrange(len(pools.rir_rows))]["path"])
        echo_b, _ = convolve_rir(echo_in, rir2)
        chg = warmup_samples + rng.randint(SEQUENCE_SAMPLES // 4, (SEQUENCE_SAMPLES * 3) // 4)
        xf = min(10 * HOP_LENGTH, chg, total_len - chg)
        s = chg - xf // 2
        echo_full = echo_a.copy()
        echo_full[s + xf :] = echo_b[s + xf :]
        blend = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        echo_full[s : s + xf] = echo_a[s : s + xf] * (1.0 - blend) + echo_b[s : s + xf] * blend
    else:
        echo_full = echo_a

    # Strictly CAUSAL positive acoustic+buffer delay: 8..95 ms (echo arrives AFTER render!)
    causal_delay_ms = rng.uniform(8.0, 95.0)
    delay_samp = int(round(causal_delay_ms * SAMPLE_RATE / 1000.0))
    echo_delayed = np.zeros_like(echo_full)
    if delay_samp < total_len:
        echo_delayed[delay_samp:] = echo_full[: total_len - delay_samp]

    # Physically valid ERL (+1..+14 dB: mic echo is quieter than digital render!)
    erl_db = rng.uniform(1.0, 14.0)
    target_echo_rms = render_rms * float(10.0 ** (-erl_db / 20.0))
    cur_echo_rms = active_rms(echo_delayed[warmup_samples:])
    if cur_echo_rms > 1e-6:
        echo_delayed = (echo_delayed * (target_echo_rms / cur_echo_rms)).astype(np.float32)

    echo_warm = echo_delayed[:warmup_samples].copy() if warmup_samples > 0 else np.zeros(0, dtype=np.float32)
    render_warm = render_full[:warmup_samples].copy() if warmup_samples > 0 else np.zeros(0, dtype=np.float32)
    echo_main = echo_delayed[warmup_samples:].copy()
    render_main = render_full[warmup_samples:].copy()

    far_meta = {
        "far_type": "same_timbre_causal_hw" if same_timbre_spk is not None else "causal_hw_rir",
        "causal_delay_ms": round(causal_delay_ms, 2),
        "erl_db": round(erl_db, 2),
        "warmup_ms": int(round(warmup_samples * 1000.0 / SAMPLE_RATE)),
        "drift_ppm": round(drift_ppm, 2),
        "static_offset_ms": round(-causal_delay_ms, 2),
        "drift_peak_ms": 0.0,
    }
    return echo_main, render_main, echo_warm, render_warm, render_ids, far_meta


def synthesize_example_dual(
    pools: SynthesisPools,
    seed: int,
    *,
    forced_scenario: str | None = None,
    forced_short: bool | None = None,
    is_train: bool = True,
    forced_apm_profile: str | None = None,
    allow_fallback_dropout: bool = True,
    causal_hw_prob: float = 0.78,
    aec_frontend: str = "linear_pbfdaf",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize deterministic 8s 16kHz 5-ch dual-tap example!

    aec_frontend='linear_pbfdaf' (RECOMMENDED): Two-Path Pure Linear PBFDAF (ZERO NLP/NS distortion, 0ms latency!).
      - Validation/Test: 100% ZERO-ORACLE using real frozen candidate-01 p_near + shipping apm_delay_process!
      - Training: causal lagged p_near_sim + shipping apm_delay_process (zero GPU-in-worker overhead).
    aec_frontend='webrtc_apm': shipping WebRTC M151 APM (HPF+AEC3+NS High).

    Channels: [0]=CaptureBeforeAec, [1]=RenderReference, [2]=CaptureAfterLinearAec/AfterAec, [3]=prop_nearend, [4]=prop_target.
    """
    rng = random.Random(seed)
    scenario = forced_scenario or choose_scenario(rng)

    use_linear = aec_frontend == "linear_pbfdaf"
    apm = None
    apm_profile = "linear_pbfdaf_2path"
    if not use_linear:
        from webrtc_apm_bridge import get_worker_apm

        if forced_apm_profile is not None:
            apm_profile = forced_apm_profile
        elif is_train:
            r_apm = rng.random()
            if r_apm < 0.82:
                apm_profile = "shipping_ns_high"
            elif r_apm < 0.96:
                apm_profile = "aec3_only"
            else:
                apm_profile = "shipping_ns_neural"
        else:
            apm_profile = "shipping_ns_high"
        apm = get_worker_apm(apm_profile)

    if scenario == "uncond_aec":
        wav4, meta = _synthesize_uncond_aec(pools, rng)
        mic_raw = wav4[:, 0]
        ren = wav4[:, 1]
        has_after_aec = 0.0 if (is_train and allow_fallback_dropout and rng.random() < 0.13) else 1.0
        if has_after_aec > 0.5:
            if use_linear:
                from linear_aec_frontend import compute_real_candidate01_pnear, simulate_causal_dtd_pnear, two_path_linear_pbfdaf

                if is_train:
                    pn = simulate_causal_dtd_pnear(decode_rle(meta["y_near_rle"], NUM_FRAMES), seed ^ 0x331)
                else:
                    pn = compute_real_candidate01_pnear(mic_raw, ren)
                post = two_path_linear_pbfdaf(mic_raw, ren, pn)
            else:
                assert apm is not None
                post = apm.process(mic_raw, ren, reset_before=True)
        else:
            post = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
        wav5 = np.column_stack((mic_raw, ren, post, wav4[:, 2], wav4[:, 3])).astype(np.float32)
        meta["apm_profile"] = apm_profile if has_after_aec > 0.5 else "none"
        meta["aec_regime"] = "uncond_real_aec"
        meta["has_after_aec"] = int(has_after_aec > 0.5)
        return wav5, meta

    if forced_short is not None:
        is_short = forced_short
    elif scenario == "owner_dt":
        is_short = rng.random() < 0.35
    elif scenario == "impostor_dt":
        is_short = rng.random() < 0.30
    elif scenario == "single_talk":
        is_short = rng.random() < 0.45
    elif scenario == "same_timbre_owner_dt":
        is_short = rng.random() < 0.25
    else:
        is_short = False

    if is_short and pools.ramc_speakers and rng.random() < 0.70:
        target_spk = pools.ramc_speakers[rng.randrange(len(pools.ramc_speakers))]
    else:
        target_spk = pools.split_speakers[rng.randrange(len(pools.split_speakers))]

    prop_target = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
    prop_impostor = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
    act_target = np.zeros(TOTAL_HOPS, dtype=bool)
    act_impostor = np.zeros(TOTAL_HOPS, dtype=bool)
    target_utt_ids: list[str] = []
    render_utt_ids: list[str] = []
    short_onsets: list[int] = []
    short_word_text = ""
    impostor_spk = ""
    impostor_kind = ""
    sub_scenario = scenario

    if scenario in ("owner_dt", "same_timbre_owner_dt"):
        prop_target, act_target, target_utt_ids, short_onsets, short_word_text = _place_speaker_segments(
            pools, target_spk, rng, is_short=is_short
        )
    elif scenario == "impostor_dt":
        word_hint = ""
        if is_short and pools.speakers[target_spk].get("short_utterances"):
            word_hint = str(rng.choice(pools.speakers[target_spk]["short_utterances"]).get("text", ""))
        impostor_spk, impostor_kind = _pick_impostor(
            pools, target_spk, rng, hard_prob=0.50, prefer_short=is_short, short_word_text=word_hint
        )
        prop_impostor, act_impostor, _, _, short_word_text = _place_speaker_segments(
            pools, impostor_spk, rng, is_short=is_short
        )
    elif scenario == "single_talk":
        is_owner = rng.random() < 0.50
        sub_scenario = "single_talk_owner" if is_owner else "single_talk_impostor"
        if is_owner:
            prop_target, act_target, target_utt_ids, short_onsets, short_word_text = _place_speaker_segments(
                pools, target_spk, rng, is_short=is_short
            )
        else:
            impostor_spk, impostor_kind = _pick_impostor(pools, target_spk, rng, hard_prob=0.55, prefer_short=is_short)
            prop_impostor, act_impostor, _, _, short_word_text = _place_speaker_segments(
                pools, impostor_spk, rng, is_short=is_short
            )
    elif scenario == "relay_overlap":
        impostor_spk, impostor_kind = _pick_impostor(pools, target_spk, rng, hard_prob=0.55, prefer_short=False)
        owner_first = rng.random() < 0.50
        do_overlap = rng.random() < 0.50
        sub_scenario = "relay_overlap_simultaneous" if do_overlap else "relay_switch"
        if do_overlap:
            b1 = (int(0.4 * SAMPLE_RATE), int(5.4 * SAMPLE_RATE))
            b2 = (int(2.4 * SAMPLE_RATE), int(7.5 * SAMPLE_RATE))
        else:
            b1 = (int(0.4 * SAMPLE_RATE), int(3.7 * SAMPLE_RATE))
            b2 = (int(4.1 * SAMPLE_RATE), int(7.6 * SAMPLE_RATE))
        owner_b, imp_b = (b1, b2) if owner_first else (b2, b1)
        prop_target, act_target, target_utt_ids, short_onsets, short_word_text = _place_speaker_segments(
            pools, target_spk, rng, is_short=False, window_bounds=owner_b
        )
        prop_impostor, act_impostor, _, _, _ = _place_speaker_segments(
            pools, impostor_spk, rng, is_short=False, window_bounds=imp_b
        )

    prop_nearend = (prop_target + prop_impostor).astype(np.float32)

    has_far = scenario in ("owner_dt", "same_timbre_owner_dt", "impostor_dt", "pure_echo") or (
        scenario == "relay_overlap" and rng.random() < 0.70
    )
    ser_db = 99.0
    ducking_applied = False
    duck_db = 0.0
    far_meta: dict[str, Any] = {"far_type": "none", "static_offset_ms": 0.0, "drift_peak_ms": 0.0}
    echo_warm = np.zeros(0, dtype=np.float32)
    render_warm = np.zeros(0, dtype=np.float32)
    aec_regime = "single_talk_ns"

    if has_far:
        same_timbre = None
        if scenario == "same_timbre_owner_dt":
            same_timbre = target_spk
        elif scenario == "pure_echo" and rng.random() < 0.35:
            same_timbre = target_spk
            sub_scenario = "pure_echo_same_timbre"
        elif scenario == "pure_echo":
            sub_scenario = "pure_echo_standard"

        use_causal_hw = rng.random() < causal_hw_prob
        if use_causal_hw:
            # 75% continuous TTS warm-up (1.2-2.4s, exact multiple of 256 samples for zero-drop block alignment!), 25% cold-start (0s)
            warmup_samples = (rng.randint(75, 150) * 256) if rng.random() < 0.75 else 0
            aec_regime = "causal_hw_warm" if warmup_samples > 0 else "causal_hw_cold"
            echo, render, echo_warm, render_warm, render_utt_ids, far_meta = _build_far_echo_causal_hardware(
                pools, rng, same_timbre_spk=same_timbre, exclude_ids=set(target_utt_ids), warmup_samples=warmup_samples
            )
            # Keep physical ERL intact! Scale prop_nearend to exact SER relative to echo!
            echo_rms = max(active_rms(echo), 1e-5)
            near_rms = active_rms(prop_nearend)
            if near_rms > 1e-5:
                ser_db = rng.uniform(-12.0, 10.0)
                desired_near_rms = echo_rms * float(10.0 ** (ser_db / 20.0))
                # Cap near_rms <= 0.22 to avoid saturating the mic while preserving ERL & SER
                if desired_near_rms > 0.22:
                    down = 0.22 / desired_near_rms
                    echo = (echo * down).astype(np.float32)
                    if echo_warm.size > 0:
                        echo_warm = (echo_warm * down).astype(np.float32)
                    desired_near_rms = 0.22
                scale_n = desired_near_rms / near_rms
                prop_nearend = (prop_nearend * scale_n).astype(np.float32)
                prop_target = (prop_target * scale_n).astype(np.float32)
                prop_impostor = (prop_impostor * scale_n).astype(np.float32)
            else:
                ser_db = -99.0
        else:
            # Hard non-stationary / drifting / severe nonlinear stress path (AEC3 struggles -> teaches fallback!)
            aec_regime = "stress_nonstationary"
            hard_far = scenario == "pure_echo" and rng.random() < 0.50
            echo, render, render_utt_ids, far_meta = _build_far_echo(
                pools, rng, same_timbre_spk=same_timbre, exclude_ids=set(target_utt_ids), hard_far=hard_far
            )
            near_rms = active_rms(prop_nearend)
            if near_rms > 1e-5:
                ser_db = rng.uniform(-12.0, 10.0)
                echo_rms = near_rms / (10.0 ** (ser_db / 20.0))
            else:
                ser_db = -99.0
                echo_rms = float(10.0 ** (rng.uniform(-28.0, -12.0) / 20.0))
            echo = scale_to_rms(echo, max(echo_rms, 1e-6))

        if active_rms(prop_nearend) > 1e-5 and rng.random() < 0.22:
            act_any = act_target | act_impostor
            if np.any(act_any):
                idxs = np.flatnonzero(act_any)
                if aec_regime.startswith("causal_hw"):
                    # Physically causal ducking: duck render at d_start, echo ducks delay_samp LATER!
                    d_s = int(idxs[0]) * HOP_LENGTH
                    d_e = int(idxs[-1]) * HOP_LENGTH
                    duck_db = rng.uniform(-18.0, -6.0)
                    dg = float(10.0 ** (duck_db / 20.0))
                    ramp = int(rng.uniform(0.015, 0.045) * SAMPLE_RATE)
                    start_d = min(render.size - 1, d_s + int(rng.uniform(0.04, 0.14) * SAMPLE_RATE))
                    end_d = min(render.size - 1, max(start_d + int(0.3 * SAMPLE_RATE), d_e + int(0.2 * SAMPLE_RATE)))
                    env_r = np.ones(render.size, dtype=np.float32)
                    r_in = min(render.size, start_d + ramp)
                    if r_in > start_d:
                        env_r[start_d:r_in] = np.linspace(1.0, dg, r_in - start_d, dtype=np.float32)
                    env_r[r_in:end_d] = dg
                    r_out = min(render.size, end_d + ramp)
                    if r_out > end_d:
                        env_r[end_d:r_out] = np.linspace(dg, 1.0, r_out - end_d, dtype=np.float32)
                    d_samp = int(round(float(far_meta.get("causal_delay_ms", 0.0)) * SAMPLE_RATE / 1000.0))
                    env_e = np.ones_like(env_r)
                    if 0 < d_samp < env_r.size:
                        env_e[d_samp:] = env_r[:-d_samp]
                    else:
                        env_e = env_r
                    render = (render * env_r).astype(np.float32)
                    echo = (echo * env_e).astype(np.float32)
                    duck_db = round(duck_db, 2)
                else:
                    render, echo, duck_db = apply_soft_ducking_ramp(
                        render, echo, int(idxs[0]) * HOP_LENGTH, int(idxs[-1]) * HOP_LENGTH, rng
                    )
                ducking_applied = True
    else:
        echo = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
        render = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)

    # Background noise (matched continuously across warm-up + main clip!)
    noise = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
    noise_warm = np.zeros(echo_warm.size, dtype=np.float32)
    noise_snr_db = 99.0
    if scenario == "pure_noise":
        aec_regime = "pure_noise_ns"
        if rng.random() < 0.15:
            sub_scenario = "pure_silence"
            noise = np.random.default_rng(seed ^ 0x9E37).normal(0.0, 1e-4, SEQUENCE_SAMPLES).astype(np.float32)
        else:
            sub_scenario = "pure_non_speech_noise"
            nrow = pools.noise_rows[rng.randrange(len(pools.noise_rows))]
            nwav = read_audio_16k(nrow["path"], max_seconds=10.0)
            noise = crop_or_place(nwav, SEQUENCE_SAMPLES, rng, random_place=False)
            noise = scale_to_rms(noise, float(10.0 ** (rng.uniform(-36.0, -14.0) / 20.0)))
    elif rng.random() < 0.65:
        nrow = pools.noise_rows[rng.randrange(len(pools.noise_rows))]
        nwav = read_audio_16k(nrow["path"], max_seconds=12.0)
        tot_n = echo_warm.size + SEQUENCE_SAMPLES
        n_full = crop_or_place(nwav, tot_n, rng, random_place=False)
        noise_snr_db = rng.uniform(8.0, 30.0) if aec_regime.startswith("causal_hw") else rng.uniform(5.0, 28.0)
        ref_rms = max(active_rms(prop_nearend + echo), 1e-4)
        n_full = scale_to_rms(n_full, ref_rms / (10.0 ** (noise_snr_db / 20.0)))
        if echo_warm.size > 0:
            noise_warm = n_full[: echo_warm.size]
            noise = n_full[echo_warm.size :]
        else:
            noise = n_full

    mic_raw = (prop_nearend + echo + noise).astype(np.float32)
    mic_warm = (echo_warm + noise_warm).astype(np.float32) if echo_warm.size > 0 else np.zeros(0, dtype=np.float32)

    # Device profile: apply ONE continuous filter across (mic_warm + mic_raw) so AEC3 filter path has ZERO jump at t=0!
    if aec_regime.startswith("causal_hw"):
        w_n = mic_warm.size
        mic_cont = np.concatenate((mic_warm, mic_raw)) if w_n > 0 else mic_raw
        r_dev = rng.random()
        if r_dev < 0.72:
            device_profile = "desktop_fullband"
            if rng.random() < 0.35:
                mic_cont = apply_random_bandwidth(mic_cont, rng)
        elif r_dev < 0.90:
            device_profile = "usb_mild_gain"
            mic_cont = apply_smooth_gain_change(mic_cont, rng)
        else:
            device_profile = "mobile_12k"
            y = resample_poly(mic_cont, 12000, SAMPLE_RATE).astype(np.float32)
            y = resample_poly(y, SAMPLE_RATE, 12000).astype(np.float32)
            mic_cont = y[: mic_cont.size] if y.size >= mic_cont.size else np.pad(y, (0, mic_cont.size - y.size))
        if w_n > 0:
            mic_warm = mic_cont[:w_n].copy()
            mic_raw = mic_cont[w_n:].copy()
        else:
            mic_raw = mic_cont
    else:
        mic_raw, device_profile = apply_device_profile(mic_raw, rng)

    # Global mic gain (aligned across mic_raw, mic_warm, prop_nearend, prop_target)
    mic_gain_db = rng.uniform(-4.0, 4.0) if aec_regime.startswith("causal_hw") else rng.uniform(-7.0, 7.0)
    mic_gain = float(10.0 ** (mic_gain_db / 20.0))
    mic_raw *= mic_gain
    if mic_warm.size > 0:
        mic_warm *= mic_gain
    prop_nearend *= mic_gain
    prop_target *= mic_gain
    prop_impostor *= mic_gain

    peak_all = float(max(np.max(np.abs(mic_raw)), np.max(np.abs(prop_nearend)), np.max(np.abs(mic_warm)) if mic_warm.size else 0.0, 1e-6))
    if peak_all > 0.96:
        safety_scale = 0.96 / peak_all
        mic_raw *= safety_scale
        if mic_warm.size > 0:
            mic_warm *= safety_scale
        prop_nearend *= safety_scale
        prop_target *= safety_scale
        prop_impostor *= safety_scale
        mic_gain_db += 20.0 * math.log10(safety_scale)

    if not aec_regime.startswith("causal_hw") and rng.random() < 0.12:
        lim = rng.uniform(0.30, 0.92)
        mic_raw = np.clip(mic_raw, -lim, lim)

    mic_raw = np.clip(sanitize(mic_raw), -1.0, 1.0).astype(np.float32)
    render = np.clip(sanitize(render), -1.0, 1.0).astype(np.float32)

    # CaptureBeforeAec: 140 Hz HPF applied continuously across (mic_warm + mic_raw) matching PortAudioDuplexService pre-AEC node!
    if mic_warm.size > 0:
        w_n = mic_warm.size
        hpf_full = np.clip(sanitize(lfilter(_HPF_B, _HPF_A, np.concatenate((mic_warm, mic_raw)))), -1.0, 1.0).astype(np.float32)
        mic_before_warm = hpf_full[:w_n].copy()
        mic_before_aec = hpf_full[w_n:].copy()
    else:
        mic_before_warm = np.zeros(0, dtype=np.float32)
        mic_before_aec = np.clip(sanitize(lfilter(_HPF_B, _HPF_A, mic_raw)), -1.0, 1.0).astype(np.float32)

    act_near = act_target | act_impostor

    # Run selected dual-tap AEC frontend (Two-Path Pure Linear PBFDAF or shipping WebRTC APM)
    has_after_aec = 0.0 if (is_train and allow_fallback_dropout and rng.random() < 0.13) else 1.0
    if has_after_aec > 0.5:
        if use_linear:
            from linear_aec_frontend import compute_real_candidate01_pnear, simulate_causal_dtd_pnear, two_path_linear_pbfdaf

            if mic_before_warm.size > 0:
                ren_w_c = np.clip(sanitize(render_warm), -1.0, 1.0).astype(np.float32)
                full_m = np.concatenate((mic_before_warm, mic_before_aec))
                full_r = np.concatenate((ren_w_c, render))
                if is_train:
                    w_hops = mic_before_warm.size // HOP_LENGTH
                    act_full = np.concatenate((np.zeros(w_hops, dtype=bool), act_near))
                    pn_full = simulate_causal_dtd_pnear(act_full, seed ^ 0x71F)
                else:
                    # 100% ZERO-ORACLE real frozen candidate-01 p_near on Validation & Test!
                    pn_full = compute_real_candidate01_pnear(full_m, full_r)
                lin_full = two_path_linear_pbfdaf(full_m, full_r, pn_full)
                mic_after_aec = np.ascontiguousarray(lin_full[mic_before_warm.size : mic_before_warm.size + SEQUENCE_SAMPLES], dtype=np.float32)
            else:
                if is_train:
                    pn_main = simulate_causal_dtd_pnear(act_near, seed ^ 0x71F)
                else:
                    pn_main = compute_real_candidate01_pnear(mic_before_aec, render)
                mic_after_aec = two_path_linear_pbfdaf(mic_before_aec, render, pn_main)
        else:
            assert apm is not None
            if mic_warm.size > 0:
                mic_after_aec = apm.process_with_warmup(
                    mic_raw,
                    render,
                    np.clip(sanitize(mic_warm), -1.0, 1.0).astype(np.float32),
                    np.clip(sanitize(render_warm), -1.0, 1.0).astype(np.float32),
                )
            else:
                mic_after_aec = apm.process(mic_raw, render, reset_before=True)
    else:
        mic_after_aec = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)

    reset_frame = 0
    gap_hops = 0
    if rng.random() < 0.15:
        reset_frame = rng.randint(25, 220)
        gap_hops = rng.randint(1, 5)

    act_overlap = act_target & act_impostor
    t_pwr = np.mean(prop_target[: TOTAL_HOPS * HOP_LENGTH].reshape(TOTAL_HOPS, HOP_LENGTH).astype(np.float64) ** 2, axis=1)
    i_pwr = np.mean(prop_impostor[: TOTAL_HOPS * HOP_LENGTH].reshape(TOTAL_HOPS, HOP_LENGTH).astype(np.float64) ** 2, axis=1)
    target_dominant = t_pwr >= (i_pwr * 0.5)
    act_ambig_overlap = act_overlap & (~target_dominant)

    y_near = act_near[1 : 1 + NUM_FRAMES]
    y_target = act_target[1 : 1 + NUM_FRAMES]
    overlap_frames = act_overlap[1 : 1 + NUM_FRAMES]
    ambig_overlap_frames = act_ambig_overlap[1 : 1 + NUM_FRAMES]

    wav5 = np.column_stack(
        (
            mic_before_aec,
            render,
            np.clip(sanitize(mic_after_aec), -1.0, 1.0),
            np.clip(sanitize(prop_nearend), -1.0, 1.0),
            np.clip(sanitize(prop_target), -1.0, 1.0),
        )
    ).astype(np.float32)

    meta = {
        "scenario": scenario,
        "sub_scenario": sub_scenario,
        "has_speaker": 1,
        "has_after_aec": int(has_after_aec > 0.5),
        "apm_profile": apm_profile if has_after_aec > 0.5 else "none",
        "aec_regime": aec_regime,
        "mode": "mixture" if (has_far and np.any(y_near)) else ("far_only" if has_far else ("near_only" if np.any(y_near) else "noise_only")),
        "device_profile": device_profile,
        "target_speaker_id": target_spk,
        "impostor_speaker_id": impostor_spk,
        "impostor_kind": impostor_kind,
        "target_utterance_ids": target_utt_ids,
        "render_utterance_ids": render_utt_ids,
        "ser_db": round(ser_db, 2),
        "noise_snr_db": round(noise_snr_db, 2),
        "mic_gain_db": round(mic_gain_db, 2),
        "ducking_applied": ducking_applied,
        "duck_db": duck_db,
        "far_meta": far_meta,
        "has_short_utterance": bool(is_short and (len(short_onsets) > 0 or scenario in ("impostor_dt", "single_talk"))),
        "short_word_text": short_word_text,
        "reset_frame": reset_frame,
        "gap_hops": gap_hops,
        "y_near_rle": encode_rle(y_near),
        "y_target_rle": encode_rle(y_target),
        "overlap_rle": encode_rle(overlap_frames),
        "ambiguous_overlap_rle": encode_rle(ambig_overlap_frames),
        "short_onset_frames": short_onsets,
    }
    return wav5, meta
