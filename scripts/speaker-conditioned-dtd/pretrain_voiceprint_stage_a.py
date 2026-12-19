from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.signal import butter, lfilter, resample_poly
from torch.utils.data import DataLoader, Dataset

from acoustic_synthesis import (
    HOP_LENGTH,
    active_rms,
    apply_compressor,
    apply_memory_nonlinearity,
    apply_quantization,
    apply_random_bandwidth,
    apply_smooth_gain_change,
    convolve_rir,
    place_at,
    shift_samples,
    trim_speech,
)
from evaluate_speaker_dtd import compute_eer, evaluate_model_on_dataset
from speaker_dtd_dataset import SpeakerDtdDataset, load_train_speaker_centroids
from speaker_dtd_model import SpeakerConditionedDtd, SpeakerDtdConfig
from speaker_dtd_objectives import WeSpeakerCentroidAamSoftmax, _in_batch_infonce

DEFAULT_CATALOG = Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\catalog\speaker_catalog.json")
DEFAULT_EMB_DIR = Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\embeddings")
DEFAULT_V5_MANIFESTS = Path(r"E:\Projects\render-aware-dtd\datasets\render-aware-dtd-v5\manifests")
DEFAULT_VAL_MANIFEST = Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\m05_data\manifests\validation.jsonl")
DEFAULT_CANDIDATE01 = Path(r"E:\Projects\render-aware-dtd\artifacts-v6\candidate-01\checkpoints\epoch-147.pt")

SAMPLE_RATE = 16000
CROP_SECONDS = 4
CROP_SAMPLES = SAMPLE_RATE * CROP_SECONDS  # 4.0s = 199 DTD frames (20ms hop)
CROP_HOPS = CROP_SAMPLES // HOP_LENGTH  # 200
CROP_FRAMES = (CROP_SAMPLES - 640) // HOP_LENGTH + 1  # 199
_HPF_B, _HPF_A = butter(2, 140.0 / (SAMPLE_RATE * 0.5), btype="highpass")


def _read_seg_16k(path: str, start_s: float, end_s: float, max_samples: int, rng: random.Random) -> np.ndarray:
    try:
        info = sf.info(path)
        sr = int(info.samplerate)
        s0 = max(0, int(round(start_s * sr)))
        e0 = min(info.frames, int(round(end_s * sr))) if end_s > start_s >= 0.0 else info.frames
        need = int(round(max_samples * sr / SAMPLE_RATE)) + sr // 4
        if e0 - s0 > need:
            off = rng.randint(0, (e0 - s0) - need)
            s0 += off
            e0 = s0 + need
        if e0 <= s0:
            return np.zeros(0, dtype=np.float32)
        wav, _ = sf.read(path, start=s0, stop=e0, dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav[:, 0]
        if sr != SAMPLE_RATE:
            g = math.gcd(sr, SAMPLE_RATE)
            wav = resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
    except Exception:
        return np.zeros(0, dtype=np.float32)
    return np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _crop_exact(wav: np.ndarray, length: int, rng: random.Random) -> np.ndarray:
    if wav.size >= length:
        st = rng.randint(0, wav.size - length)
        return wav[st : st + length].copy()
    return np.pad(wav, (0, length - wav.size)).astype(np.float32)


def _apply_device_profile_len(mic: np.ndarray, rng: random.Random) -> np.ndarray:
    n = mic.size
    roll = rng.random()
    if roll < 0.30:
        mid_sr = rng.choice((8000, 12000))
        y = resample_poly(mic, mid_sr, SAMPLE_RATE).astype(np.float32)
        y = resample_poly(y, SAMPLE_RATE, mid_sr).astype(np.float32)
        if y.size >= n:
            y = y[:n]
        else:
            y = np.pad(y, (0, n - y.size))
        y = apply_compressor(y, rng)
        y = apply_quantization(y, rng.randint(10, 15))
        return y
    if roll < 0.55:
        y = apply_smooth_gain_change(mic, rng)
        y = apply_compressor(y, rng)
        return y
    return apply_random_bandwidth(mic, rng) if rng.random() < 0.45 else mic


def _hop_activity_crop(early: np.ndarray, is_short: bool) -> np.ndarray:
    frames = early[: CROP_HOPS * HOP_LENGTH].reshape(CROP_HOPS, HOP_LENGTH)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    seg_rms = active_rms(early)
    if seg_rms <= 1e-6:
        return np.zeros(CROP_FRAMES, dtype=np.float32)
    thr = max(0.0005, seg_rms * 0.08)
    act = rms >= thr
    max_gap = 1 if is_short else 3
    idx = np.flatnonzero(act)
    for left, right in zip(idx[:-1], idx[1:]):
        if 0 < int(right - left - 1) <= max_gap:
            act[left + 1 : right] = True
    return act[1 : 1 + CROP_FRAMES].astype(np.float32)


class StageAOnlineVoiceprintDataset(Dataset):
    """Curriculum acoustic-hardened online Stage A across all 3,735 train speakers + clean ch2 de-echo target."""

    def __init__(
        self,
        train_spk_compact: dict[str, tuple[str, list[tuple[str, float, float, str]], list[tuple[str, float, float, str]]]],
        train_cls_map: dict[str, int],
        train_centroids: np.ndarray,
        hard_neg_map: dict[str, list[int]],
        spk_slices: dict[str, tuple[int, int]],
        spk_utt_pos: dict[str, dict[str, int]],
        emb_dir: Path,
        farend_paths: list[str],
        noise_paths: list[str],
        rir_paths: list[str],
        *,
        samples_per_epoch: int = 20000,
        curriculum_epochs: int = 6,
        seed: int = 20261219,
        dual_tap: bool = False,
        aec_frontend: str = "linear_pbfdaf",
    ):
        self.spk_ids = sorted(train_cls_map.keys())
        self.train_spk_compact = train_spk_compact
        self.train_cls_map = train_cls_map
        self.train_centroids = train_centroids
        self.hard_neg_map = hard_neg_map
        self.spk_slices = spk_slices
        self.spk_utt_pos = spk_utt_pos
        self.emb_dir = emb_dir
        self.farend_paths = farend_paths
        self.noise_paths = noise_paths
        self.rir_paths = rir_paths
        self.samples_per_epoch = samples_per_epoch
        self.curriculum_epochs = max(1, int(curriculum_epochs))
        self.seed = seed
        self.dual_tap = bool(dual_tap)
        self.aec_frontend = str(aec_frontend)
        self.epoch = 1

        self._w500: np.ndarray | None = None
        self._aug: np.ndarray | None = None
        self._whole: np.ndarray | None = None
        self._rir_cache: dict[int, np.ndarray] = {}

    def _ensure_mmap(self) -> None:
        if self._w500 is None:
            self._w500 = np.load(self.emb_dir / "embeddings_w500.fp16.npy", mmap_mode="r")
            self._aug = np.load(self.emb_dir / "embeddings_aug.fp16.npy", mmap_mode="r")
            self._whole = np.load(self.emb_dir / "embeddings_whole.fp16.npy", mmap_mode="r")

    def _get_rir(self, rng: random.Random) -> np.ndarray:
        idx = rng.randrange(len(self.rir_paths))
        cached = self._rir_cache.get(idx)
        if cached is not None:
            return cached
        wav = _read_seg_16k(self.rir_paths[idx], 0.0, -1.0, SAMPLE_RATE * 2, rng)
        if len(self._rir_cache) < 320 and wav.size > 0:
            self._rir_cache[idx] = wav
        return wav

    def _sample_enroll_loo(self, spk: str, exclude_uid: str, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
        self._ensure_mmap()
        assert self._w500 is not None and self._aug is not None and self._whole is not None
        s, e = self.spk_slices[spk]
        n = e - s
        pos_map = self.spk_utt_pos[spk]
        excl = pos_map.get(exclude_uid, -1)
        avail = [i for i in range(n) if i != excl] or list(range(n))
        k = min(rng.choice((1, 2, 3, 5)), len(avail))
        chosen = np_rng.choice(avail, size=k, replace=False) if len(avail) > k else np.array(avail, dtype=np.int64)
        g_idx = s + chosen
        roll = rng.random()
        if roll < 0.55:
            vecs = np.asarray(self._w500[g_idx], dtype=np.float32)
        elif roll < 0.80:
            vecs = np.asarray(self._aug[g_idx], dtype=np.float32)
        else:
            vecs = np.asarray(self._whole[g_idx], dtype=np.float32)
        mean_v = vecs.sum(axis=0, dtype=np.float64)
        emb = (mean_v / max(float(np.linalg.norm(mean_v)), 1e-8)).astype(np.float32)
        if rng.random() < 0.35:
            emb = emb + np_rng.normal(0.0, rng.uniform(0.015, 0.045), size=256).astype(np.float32)
            emb = (emb / max(float(np.linalg.norm(emb)), 1e-8)).astype(np.float32)
        return emb

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        seed_i = self.seed + self.epoch * 999983 + idx * 7919
        rng = random.Random(seed_i)
        np_rng = np.random.default_rng(seed_i)

        # Smooth curriculum ramp from clean-anchored ep 1 -> full hard acoustic mastery at ep >= curriculum_epochs+1!
        prog = min(1.0, max(0.0, (self.epoch - 1) / float(self.curriculum_epochs)))
        short_prob = 0.08 + 0.17 * prog       # 0.08 -> 0.25
        rir_prob = 0.15 + 0.50 * prog         # 0.15 -> 0.65
        echo_prob = 0.30 + 0.38 * prog        # 0.30 -> 0.68
        hard_ser_prob = 0.08 + 0.37 * prog    # 0.08 -> 0.45
        noise_prob = 0.25 + 0.30 * prog       # 0.25 -> 0.55
        dev_prob = 0.12 + 0.38 * prog         # 0.12 -> 0.50
        max_off_ms = 25.0 + 115.0 * prog      # 25ms -> 140ms

        spk = self.spk_ids[(idx + self.epoch * 131) % len(self.spk_ids)]
        corpus, utts, short_utts = self.train_spk_compact[spk]
        cls_id = self.train_cls_map[spk]

        is_short = rng.random() < short_prob
        wav = np.zeros(0, dtype=np.float32)
        used_uid = ""
        if is_short and short_utts:
            p, s_s, e_s, uid = short_utts[rng.randrange(len(short_utts))]
            wav = _read_seg_16k(p, s_s, e_s, int(1.5 * SAMPLE_RATE), rng)
            used_uid = uid
        if wav.size < int(0.18 * SAMPLE_RATE) or active_rms(wav) <= 1e-4:
            p, s_s, e_s, uid = utts[rng.randrange(len(utts))]
            wav = trim_speech(_read_seg_16k(p, s_s, e_s, CROP_SAMPLES, rng))
            used_uid = uid
            if is_short and wav.size > int(0.35 * SAMPLE_RATE):
                dur = rng.randint(int(0.28 * SAMPLE_RATE), min(wav.size, int(0.85 * SAMPLE_RATE)))
                st = rng.randint(0, wav.size - dur)
                wav = wav[st : st + dur].copy()
                fade = min(160, wav.size // 4)
                wav[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
                wav[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
            else:
                is_short = False

        if is_short:
            onset = rng.randint(int(0.25 * SAMPLE_RATE), max(int(0.25 * SAMPLE_RATE), CROP_SAMPLES - wav.size - int(0.25 * SAMPLE_RATE)))
            dry_near = place_at(wav, CROP_SAMPLES, onset)
        elif rng.random() < 0.45:
            onset = rng.randint(int(0.20 * SAMPLE_RATE), int(1.40 * SAMPLE_RATE))
            clip_len = min(wav.size, CROP_SAMPLES - onset)
            dry_near = place_at(wav[:clip_len], CROP_SAMPLES, onset)
        else:
            onset = rng.randint(0, int(0.20 * SAMPLE_RATE))
            clip_len = min(wav.size, CROP_SAMPLES - onset)
            dry_near = place_at(wav[:clip_len], CROP_SAMPLES, onset)

        if self.rir_paths and corpus != "but_replayed" and rng.random() < rir_prob:
            near, early_near = convolve_rir(dry_near, self._get_rir(rng))
        else:
            near, early_near = dry_near, dry_near

        near_rms = active_rms(near)
        if near_rms > 1e-6:
            target_rms = float(10.0 ** (rng.uniform(-27.0, -16.0) / 20.0))
            sc_n = target_rms / near_rms
            near = (near * sc_n).astype(np.float32)
            early_near = (early_near * sc_n).astype(np.float32)
            near_rms = target_rms
        else:
            near_rms = 0.05

        y_near = _hop_activity_crop(early_near, is_short=is_short)

        echo_warm = np.zeros(0, dtype=np.float32)
        ren_warm = np.zeros(0, dtype=np.float32)
        is_causal_hw = False

        if self.farend_paths and rng.random() < echo_prob:
            if self.dual_tap and rng.random() < 0.78:
                is_causal_hw = True
                warm_len = (rng.randint(60, 110) * 256) if rng.random() < 0.75 else 0
                tot_len = warm_len + CROP_SAMPLES
                if rng.random() < 0.15 and len(utts) > 1:
                    other_utts = [u for u in utts if u[3] != used_uid] or utts
                    p_f, s_f, e_f, _ = other_utts[rng.randrange(len(other_utts))]
                    ren_full = _crop_exact(_read_seg_16k(p_f, s_f, e_f, tot_len, rng), tot_len, rng)
                else:
                    fp = self.farend_paths[rng.randrange(len(self.farend_paths))]
                    ren_full = _crop_exact(_read_seg_16k(fp, 0.0, -1.0, tot_len, rng), tot_len, rng)
                r_rms_cur = active_rms(ren_full)
                ren_target_rms = float(10.0 ** (rng.uniform(-22.0, -13.0) / 20.0))
                if r_rms_cur > 1e-6:
                    ren_full = np.clip(ren_full * (ren_target_rms / r_rms_cur), -0.95, 0.95).astype(np.float32)

                echo_in = ren_full.copy()
                if rng.random() < 0.50:
                    echo_in = apply_random_bandwidth(echo_in, rng)
                if rng.random() < 0.35:
                    drv = rng.uniform(1.1, 2.0)
                    echo_in = np.nan_to_num(np.tanh(drv * echo_in) / math.tanh(drv), nan=0.0).astype(np.float32)
                if self.rir_paths and rng.random() < 0.85:
                    echo_in, _ = convolve_rir(echo_in, self._get_rir(rng))

                delay_samp = int(round(rng.uniform(8.0, 95.0) * SAMPLE_RATE / 1000.0))
                echo_del = np.zeros_like(echo_in)
                if delay_samp < tot_len:
                    echo_del[delay_samp:] = echo_in[: tot_len - delay_samp]

                erl_db = rng.uniform(1.0, 14.0)
                t_e_rms = ren_target_rms * float(10.0 ** (-erl_db / 20.0))
                cur_e_rms = active_rms(echo_del[warm_len:])
                if cur_e_rms > 1e-6:
                    echo_del = (echo_del * (t_e_rms / cur_e_rms)).astype(np.float32)
                else:
                    t_e_rms = 0.04

                ser_db = rng.uniform(-11.0, 0.0) if rng.random() < hard_ser_prob else rng.uniform(0.0, 12.0)
                des_n_rms = t_e_rms * float(10.0 ** (ser_db / 20.0))
                if des_n_rms > 0.22:
                    down = 0.22 / des_n_rms
                    echo_del = (echo_del * down).astype(np.float32)
                    des_n_rms = 0.22
                if near_rms > 1e-6:
                    near = (near * (des_n_rms / near_rms)).astype(np.float32)
                    near_rms = des_n_rms

                if warm_len > 0:
                    echo_warm = echo_del[:warm_len].copy()
                    ren_warm = ren_full[:warm_len].copy()
                echo = echo_del[warm_len:].copy()
                ren_out = ren_full[warm_len:].copy()
            else:
                if rng.random() < 0.15 and len(utts) > 1:
                    other_utts = [u for u in utts if u[3] != used_uid] or utts
                    p_f, s_f, e_f, _ = other_utts[rng.randrange(len(other_utts))]
                    ren = _crop_exact(_read_seg_16k(p_f, s_f, e_f, CROP_SAMPLES, rng), CROP_SAMPLES, rng)
                else:
                    fp = self.farend_paths[rng.randrange(len(self.farend_paths))]
                    ren = _crop_exact(_read_seg_16k(fp, 0.0, -1.0, CROP_SAMPLES, rng), CROP_SAMPLES, rng)

                ren_rms = active_rms(ren)
                if ren_rms > 1e-6:
                    ren = (ren * (float(10.0 ** (rng.uniform(-24.0, -14.0) / 20.0)) / ren_rms)).astype(np.float32)
                echo_in = ren.copy()
                if rng.random() < 0.45:
                    echo_in = apply_random_bandwidth(echo_in, rng)
                if rng.random() < 0.35:
                    echo_in = apply_memory_nonlinearity(echo_in, rng)
                if self.rir_paths and rng.random() < 0.75:
                    echo_in, _ = convolve_rir(echo_in, self._get_rir(rng))

                ser_db = rng.uniform(-11.0, 0.0) if rng.random() < hard_ser_prob else rng.uniform(0.0, 14.0)
                e_rms = active_rms(echo_in)
                if e_rms > 1e-6:
                    echo = (echo_in * ((near_rms / (10.0 ** (ser_db / 20.0))) / e_rms)).astype(np.float32)
                else:
                    echo = np.zeros(CROP_SAMPLES, dtype=np.float32)

                phys_delay = rng.randint(0, int(0.08 * SAMPLE_RATE))
                echo = shift_samples(echo, phys_delay)
                ren_out = shift_samples(ren, phys_delay)
                off_samp = int(round(rng.uniform(-max_off_ms, max_off_ms) * SAMPLE_RATE / 1000.0))
                ren_out = shift_samples(ren_out, off_samp)
        else:
            echo = np.zeros(CROP_SAMPLES, dtype=np.float32)
            ren_out = np.zeros(CROP_SAMPLES, dtype=np.float32)

        mic_raw = (near + echo).astype(np.float32)
        mic_warm = echo_warm.copy() if echo_warm.size > 0 else np.zeros(0, dtype=np.float32)
        if self.noise_paths and rng.random() < noise_prob:
            npth = self.noise_paths[rng.randrange(len(self.noise_paths))]
            tot_n = mic_warm.size + CROP_SAMPLES
            nw_full = _crop_exact(_read_seg_16k(npth, 0.0, -1.0, tot_n, rng), tot_n, rng)
            n_rms = active_rms(nw_full)
            if n_rms > 1e-6:
                snr_db = rng.uniform(6.0, 28.0)
                sc_no = (max(near_rms, active_rms(echo), 1e-4) / (10.0 ** (snr_db / 20.0))) / n_rms
                if mic_warm.size > 0:
                    mic_warm = (mic_warm + nw_full[: mic_warm.size] * sc_no).astype(np.float32)
                    mic_raw = (mic_raw + nw_full[mic_warm.size :] * sc_no).astype(np.float32)
                else:
                    mic_raw = (mic_raw + nw_full * sc_no).astype(np.float32)

        if not is_causal_hw and rng.random() < dev_prob:
            mic_raw = _apply_device_profile_len(mic_raw, rng)
        elif is_causal_hw and rng.random() < 0.30:
            w_n = mic_warm.size
            mic_cont = apply_random_bandwidth(np.concatenate((mic_warm, mic_raw)) if w_n > 0 else mic_raw, rng)
            if w_n > 0:
                mic_warm = mic_cont[:w_n].copy()
                mic_raw = mic_cont[w_n:].copy()
            else:
                mic_raw = mic_cont

        mic_raw = np.clip(np.nan_to_num(mic_raw, nan=0.0), -0.98, 0.98).astype(np.float32)
        ren_out = np.clip(np.nan_to_num(ren_out, nan=0.0), -0.98, 0.98).astype(np.float32)

        if mic_warm.size > 0:
            w_n = mic_warm.size
            hpf_all = np.clip(np.nan_to_num(lfilter(_HPF_B, _HPF_A, np.concatenate((mic_warm, mic_raw))), nan=0.0), -0.98, 0.98).astype(np.float32)
            mic_hpf_warm = hpf_all[:w_n].copy()
            mic = hpf_all[w_n:].copy()
        else:
            mic_hpf_warm = np.zeros(0, dtype=np.float32)
            mic = np.clip(np.nan_to_num(lfilter(_HPF_B, _HPF_A, mic_raw), nan=0.0), -0.98, 0.98).astype(np.float32)

        if self.dual_tap:
            # 14% full has_after_aec=0 fallback dropout so pre-AEC pathway stays sharp!
            if rng.random() < 0.14:
                mic_after = np.zeros(CROP_SAMPLES, dtype=np.float32)
                has_aec = 0.0
            elif self.aec_frontend == "linear_pbfdaf":
                from linear_aec_frontend import simulate_causal_dtd_pnear, two_path_linear_pbfdaf

                if mic_hpf_warm.size > 0:
                    full_m = np.concatenate((mic_hpf_warm, mic))
                    full_r = np.concatenate((np.clip(np.nan_to_num(ren_warm, nan=0.0), -0.98, 0.98).astype(np.float32), ren_out))
                    w_hops = mic_hpf_warm.size // HOP_LENGTH
                    act_full = np.concatenate((np.zeros(w_hops, dtype=np.float32), y_near))
                    pn_full = simulate_causal_dtd_pnear(act_full > 0.5, seed_i ^ 0x71F)
                    lin_full = two_path_linear_pbfdaf(full_m, full_r, pn_full)
                    mic_after = np.ascontiguousarray(lin_full[mic_hpf_warm.size : mic_hpf_warm.size + CROP_SAMPLES], dtype=np.float32)
                elif float(np.max(np.abs(ren_out))) > 1e-4:
                    pn_main = simulate_causal_dtd_pnear(y_near > 0.5, seed_i ^ 0x71F)
                    mic_after = two_path_linear_pbfdaf(mic, ren_out, pn_main)
                else:
                    # Single-talk (render == 0): linear PBFDAF is mathematically exact identity = mic!
                    mic_after = mic.copy()
                has_aec = 1.0
            else:
                from webrtc_apm_bridge import get_worker_apm

                r_p = rng.random()
                prof = "shipping_ns_high" if r_p < 0.82 else ("aec3_only" if r_p < 0.96 else "shipping_ns_neural")
                apm = get_worker_apm(prof)
                if mic_warm.size > 0:
                    mic_after = apm.process_with_warmup(
                        mic_raw,
                        ren_out,
                        np.clip(np.nan_to_num(mic_warm, nan=0.0), -0.98, 0.98).astype(np.float32),
                        np.clip(np.nan_to_num(ren_warm, nan=0.0), -0.98, 0.98).astype(np.float32),
                    )
                else:
                    mic_after = apm.process(mic_raw, ren_out, reset_before=True)
                has_aec = 1.0
        else:
            mic_after = np.zeros(CROP_SAMPLES, dtype=np.float32)
            has_aec = 0.0

        clean_near_hpf = np.clip(np.nan_to_num(lfilter(_HPF_B, _HPF_A, near), nan=0.0), -0.98, 0.98).astype(np.float32)

        e_pos = self._sample_enroll_loo(spk, used_uid, rng, np_rng)
        hard_cands = self.hard_neg_map.get(spk, [])
        if hard_cands and rng.random() < 0.65:
            neg_cls = hard_cands[rng.randrange(len(hard_cands))]
        else:
            neg_cls = rng.randrange(len(self.spk_ids))
            if neg_cls == cls_id:
                neg_cls = (neg_cls + 1) % len(self.spk_ids)
        neg_spk = self.spk_ids[neg_cls]
        e_neg = self._sample_enroll_loo(neg_spk, "", rng, np_rng)

        return (
            torch.from_numpy(mic),
            torch.from_numpy(ren_out),
            torch.from_numpy(mic_after),
            torch.tensor([has_aec], dtype=torch.float32),
            torch.from_numpy(clean_near_hpf),
            torch.from_numpy(y_near),
            torch.tensor(cls_id, dtype=torch.long),
            torch.from_numpy(self.train_centroids[cls_id]),
            torch.from_numpy(e_pos),
            torch.from_numpy(e_neg),
        )


def _deecho_spectral_loss(clean_mel_hat: torch.Tensor, target_mel: torch.Tensor, y_near_20ms: torch.Tensor) -> torch.Tensor:
    """80-bin supervised spectral de-echo loss on active near-end 10ms sub-frames."""
    w2 = y_near_20ms.repeat_interleave(2, dim=1)  # [B, 2T]
    denom = (w2.sum() * float(clean_mel_hat.shape[-1])).clamp_min(1.0)
    hat = clean_mel_hat.float()
    tgt = target_mel.float()
    l_raw = (F.smooth_l1_loss(hat, tgt, reduction="none") * w2.unsqueeze(-1)).sum() / denom
    # Shape-invariant per-frame CMVN reconstruction (cancels gain differences from device AGC!)
    h_mu = hat.mean(dim=-1, keepdim=True)
    h_std = torch.sqrt((hat - h_mu).square().mean(dim=-1, keepdim=True) + 1e-5)
    t_mu = tgt.mean(dim=-1, keepdim=True)
    t_std = torch.sqrt((tgt - t_mu).square().mean(dim=-1, keepdim=True) + 1e-5)
    l_shape = (F.smooth_l1_loss((hat - h_mu) / h_std, (tgt - t_mu) / t_std, reduction="none") * w2.unsqueeze(-1)).sum() / denom
    return l_raw + 0.7 * l_shape


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage A Curriculum: Voiceprint + De-Echo pretraining on all 3,735 speakers.")
    p.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    p.add_argument("--emb-dir", type=Path, default=DEFAULT_EMB_DIR)
    p.add_argument("--v5-manifests", type=Path, default=DEFAULT_V5_MANIFESTS)
    p.add_argument("--val-manifest", type=Path, default=DEFAULT_VAL_MANIFEST)
    p.add_argument("--candidate01-ckpt", type=Path, default=DEFAULT_CANDIDATE01)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--speaker-arch", choices=["arch_d", "arch_e", "arch_e_dual", "arch_f"], default="arch_e_dual")
    p.add_argument("--aec-frontend", choices=["linear_pbfdaf", "webrtc_apm"], default="linear_pbfdaf")
    p.add_argument("--init-from", type=Path, default=None, help="Optional checkpoint to warm-start speaker branch weights")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--curriculum-epochs", type=int, default=6)
    p.add_argument("--samples-per-epoch", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def main() -> None:
    torch.backends.cudnn.enabled = False
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cat_raw = json.loads(args.catalog.read_text(encoding="utf-8"))["speakers"]
    idx_data = json.loads((args.emb_dir / "embedding_index.json").read_text(encoding="utf-8"))
    all_centroids = np.load(args.emb_dir / "speaker_centroids_w500.fp32.npy")
    train_centroids, train_cls_map = load_train_speaker_centroids(args.emb_dir)

    train_spk_compact: dict[str, tuple[str, list[tuple[str, float, float, str]], list[tuple[str, float, float, str]]]] = {}
    hard_neg_map: dict[str, list[int]] = {}
    spk_slices: dict[str, tuple[int, int]] = {}
    spk_utt_pos: dict[str, dict[str, int]] = {}

    for spk in train_cls_map:
        info = cat_raw[spk]
        utts = [(u["path"], float(u.get("start_s", 0.0)), float(u.get("end_s", -1.0)), str(u["utt_id"])) for u in info["utterances"]]
        shorts = [(u["path"], float(u.get("start_s", 0.0)), float(u.get("end_s", -1.0)), str(u["utt_id"])) for u in info.get("short_utterances", [])]
        train_spk_compact[spk] = (str(info["corpus"]), utts, shorts)
        meta = idx_data["speakers"][spk]
        spk_slices[spk] = (int(meta["emb_slice"][0]), int(meta["emb_slice"][1]))
        spk_utt_pos[spk] = {uid: i for i, uid in enumerate(meta["utt_ids"])}
        h_set: list[int] = []
        for key in ("partners", "same_corpus_hard", "top32_hard"):
            for cand in meta.get(key, [])[:16]:
                if cand in train_cls_map and cand != spk:
                    h_set.append(train_cls_map[cand])
        hard_neg_map[spk] = h_set

    farend_paths = [json.loads(l)["path"] for l in (args.v5_manifests / "farend_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    noise_paths = [json.loads(l)["path"] for l in (args.v5_manifests / "noise_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rir_paths = [json.loads(l)["path"] for l in (args.v5_manifests / "rir_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    val_ds = SpeakerDtdDataset(args.val_manifest, args.emb_dir, is_train=False, seed=20261219 + 777)

    val_spks = sorted(s for s, m in idx_data["speakers"].items() if m["split"] == "validation")
    rng_v = random.Random(20261219)
    # Build clean same-corpus + cross-corpus trials (195 unseen val speakers!)
    v_mics, v_posts, v_spks_list = [], [], []
    is_dual = args.speaker_arch == "arch_e_dual"
    v_apm = None
    if is_dual and args.aec_frontend == "webrtc_apm":
        from webrtc_apm_bridge import get_worker_apm
        v_apm = get_worker_apm("shipping_ns_high")
    for s in val_spks:
        u = cat_raw[s]["utterances"][0]
        w_raw = _crop_exact(_read_seg_16k(u["path"], float(u.get("start_s", 0.0)), float(u.get("end_s", -1.0)), 48000, rng_v), 48000, rng_v)
        w_raw = np.clip(w_raw * (0.08 / (active_rms(w_raw) + 1e-6)), -0.95, 0.95).astype(np.float32)
        w = np.clip(lfilter(_HPF_B, _HPF_A, w_raw), -0.98, 0.98).astype(np.float32)
        v_mics.append(w)
        if v_apm is not None:
            v_posts.append(v_apm.process(w_raw, np.zeros_like(w_raw), reset_before=True))
        elif is_dual:
            v_posts.append(w)
        v_spks_list.append(s)
    v_mics_t = torch.from_numpy(np.stack(v_mics)).cuda()
    v_zeros_t = torch.zeros_like(v_mics_t)
    v_posts_t = torch.from_numpy(np.stack(v_posts)).cuda() if v_posts else None
    w500_all = np.load(args.emb_dir / "embeddings_w500.fp16.npy", mmap_mode="r")
    v_loo_cent = {}
    for s in val_spks:
        sl = idx_data["speakers"][s]["emb_slice"]
        vs = np.asarray(w500_all[sl[0] : sl[1]], dtype=np.float32)
        if len(vs) > 1:
            vs = vs[1:]
        m_v = vs.mean(axis=0)
        v_loo_cent[s] = (m_v / max(float(np.linalg.norm(m_v)), 1e-8)).astype(np.float32)

    device = torch.device("cuda")
    cfg = SpeakerDtdConfig(speaker_arch=args.speaker_arch, mic_norm_mode="freq_ema_cmn")
    model = SpeakerConditionedDtd(cfg)
    backbone_info = model.load_frozen_backbone(args.candidate01_ckpt)
    if args.init_from is not None:
        init_ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        miss, unexp = model.load_state_dict(init_ck["model_state"], strict=False)
        backbone_info = model.load_frozen_backbone(args.candidate01_ckpt)
        print(f"[Stage A init_from] Loaded {args.init_from} (missing={len(miss)}, unexpected={len(unexp)})", flush=True)
    model.to(device)
    assert sum(p.numel() for p in model.backbone.parameters() if p.requires_grad) == 0

    aam = WeSpeakerCentroidAamSoftmax(train_centroids, scale=24.0, margin=0.20, max_frames=4096).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=2e-4)
    scaler = torch.amp.GradScaler("cuda")
    ds = StageAOnlineVoiceprintDataset(
        train_spk_compact,
        train_cls_map,
        train_centroids,
        hard_neg_map,
        spk_slices,
        spk_utt_pos,
        args.emb_dir,
        farend_paths,
        noise_paths,
        rir_paths,
        samples_per_epoch=args.samples_per_epoch,
        curriculum_epochs=args.curriculum_epochs,
        dual_tap=is_dual,
        aec_frontend=args.aec_frontend,
    )

    best_score = 999.0
    history = []
    cpx = model.complexity()
    print(
        f"[Stage A Curriculum] arch={args.speaker_arch} params={cpx.total_parameters:,} (train={cpx.trainable_parameters:,}) "
        f"MMAC/s={cpx.total_macs_per_second/1e6:.1f} train_spks={len(train_cls_map)} samples/ep={args.samples_per_epoch} "
        f"epochs={args.epochs} (curr={args.curriculum_epochs}) bs={args.batch_size}",
        flush=True,
    )

    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        ds.epoch = ep
        lr_now = args.lr if ep <= 2 else (4e-5 + 0.5 * (args.lr - 4e-5) * (1.0 + math.cos(math.pi * (ep - 2) / max(1, args.epochs - 2))))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        loader = DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            persistent_workers=False,
            pin_memory=True,
            drop_last=True,
        )
        model.train(True)
        assert not model.backbone.training
        tot_aam, tot_cos, tot_nce, tot_deecho, tot_ver, steps = 0.0, 0.0, 0.0, 0.0, 0.0, 0

        for mic, ren, mic_after, has_aec, clean_near, y_near, cls_id, teach, e_pos, e_neg in loader:
            mic = mic.to(device, non_blocking=True)
            ren = ren.to(device, non_blocking=True)
            mic_after = mic_after.to(device, non_blocking=True)
            has_aec = has_aec.to(device, non_blocking=True)
            clean_near = clean_near.to(device, non_blocking=True)
            y_near = y_near.to(device, non_blocking=True)
            cls_id = cls_id.to(device, non_blocking=True)
            teach = teach.to(device, non_blocking=True)
            e_pos = e_pos.to(device, non_blocking=True)
            e_neg = e_neg.to(device, non_blocking=True)
            has_one = torch.ones((mic.shape[0], 1), device=device, dtype=torch.float32)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                if args.speaker_arch == "arch_f":
                    logit_near, h_enc, z, z_fast_f, z_med_f, p_near_det, clean_mel_hat, _, _, _ = model.encode_arch_f(mic, ren)
                    assert model.mel10_frontend is not None
                    target_mel = model.mel10_frontend(clean_near).detach()
                    loss_deecho = _deecho_spectral_loss(clean_mel_hat, target_mel, y_near)
                elif args.speaker_arch == "arch_e_dual":
                    logit_near, h_enc, z, z_fast_f, z_med_f, p_near_det, _, _, _ = model.encode_arch_e_dual(
                        mic, ren, microphone_after_aec=mic_after, has_after_aec=has_aec
                    )
                    loss_deecho = torch.zeros((), device=device)
                else:
                    logit_near, h_enc, z, z_fast_f, z_med_f, p_near_det, _, _, _ = model.encode_arch_e(mic, ren)
                    loss_deecho = torch.zeros((), device=device)

                z_fast = z_fast_f.float()
                z_med = z_med_f.float()
                w_act = y_near

                cnt = w_act.sum(dim=1)
                valid_u = cnt >= 5.0
                z_utt = F.normalize((z.float() * w_act.unsqueeze(-1).float()).sum(dim=1) / cnt.unsqueeze(-1).clamp_min(1.0), p=2, dim=-1, eps=1e-6)

                act_den = w_act.sum().clamp_min(1.0)
                t_exp = teach.unsqueeze(1).float()
                loss_cos_utt = (1.0 - (z_utt[valid_u] * teach[valid_u].float()).sum(dim=-1)).mean() if torch.any(valid_u) else torch.zeros((), device=device)
                loss_cos_med = ((1.0 - (z_med * t_exp).sum(dim=-1)) * w_act).sum() / act_den
                loss_cos_fast = ((1.0 - (z_fast * t_exp).sum(dim=-1)) * w_act).sum() / act_den
                loss_cos_inst = ((1.0 - (z.float() * t_exp).sum(dim=-1)) * w_act).sum() / act_den
                loss_cos = loss_cos_utt + 0.6 * loss_cos_med + 0.5 * loss_cos_fast + 0.3 * loss_cos_inst

                act_bool = w_act > 0.5
                cls_exp = cls_id.unsqueeze(1).expand(-1, z.shape[1])
                loss_aam_utt = aam(z_utt[valid_u], cls_id[valid_u]) if torch.any(valid_u) else torch.zeros((), device=device)
                if torch.any(act_bool):
                    lbl_f = cls_exp[act_bool]
                    loss_aam = loss_aam_utt + 0.30 * aam(z_med[act_bool], lbl_f) + 0.20 * aam(z_fast[act_bool], lbl_f)
                else:
                    loss_aam = loss_aam_utt

                loss_nce = _in_batch_infonce(z_utt[valid_u], teach[valid_u], cls_id[valid_u], temp=0.07) if int(valid_u.sum()) >= 4 else torch.zeros((), device=device)

                # Zero-cost multi-impostor verification + clip-peak impostor suppression!
                logit_pos, _ = model.score_arch_e_head(h_enc, z, z_fast_f, z_med_f, e_pos, has_one)
                logit_neg_hard, _ = model.score_arch_e_head(h_enc, z, z_fast_f, z_med_f, e_neg, has_one)
                e_roll = torch.roll(e_pos, shifts=1, dims=0)
                roll_valid = (torch.roll(cls_id, shifts=1, dims=0) != cls_id).float().unsqueeze(1)
                logit_neg_rand, _ = model.score_arch_e_head(h_enc, z, z_fast_f, z_med_f, e_roll, has_one)

                bce_pos = (F.binary_cross_entropy_with_logits(logit_pos, torch.ones_like(logit_pos), reduction="none") * w_act).sum() / act_den
                bce_neg_h = (F.binary_cross_entropy_with_logits(logit_neg_hard, torch.zeros_like(logit_neg_hard), reduction="none") * w_act).sum() / act_den
                bce_neg_r = (F.binary_cross_entropy_with_logits(logit_neg_rand, torch.zeros_like(logit_neg_rand), reduction="none") * w_act * roll_valid).sum() / (w_act * roll_valid).sum().clamp_min(1.0)
                # Suppress clip-level impostor spikes directly!
                p_nh = (torch.sigmoid(logit_neg_hard) * w_act).max(dim=1).values
                p_nr = (torch.sigmoid(logit_neg_rand) * w_act * roll_valid).max(dim=1).values
                peak_hn = 0.5 * (p_nh.square().mean() + p_nr.square().mean())
                loss_ver = 0.50 * bce_pos + 0.35 * bce_neg_h + 0.15 * bce_neg_r + 0.35 * peak_hn

                loss = 2.0 * loss_cos + 0.35 * loss_aam + 0.35 * loss_nce + 0.80 * loss_ver + 0.60 * loss_deecho

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 3.0)
            scaler.step(opt)
            scaler.update()
            tot_aam += float(loss_aam.item())
            tot_cos += float(loss_cos.item())
            tot_nce += float(loss_nce.item())
            tot_deecho += float(loss_deecho.item())
            tot_ver += float(loss_ver.item())
            steps += 1

        # Eval clean cross/same-corpus EER + FULL 1,000-clip m05_data validation!
        model.eval()
        with torch.no_grad():
            if is_dual and v_posts_t is not None:
                o_cl = model(
                    v_mics_t,
                    v_zeros_t,
                    torch.zeros((len(v_spks_list), 256), device=device),
                    torch.ones((len(v_spks_list), 1), device=device),
                    microphone_after_aec=v_posts_t,
                    has_after_aec=torch.ones((len(v_spks_list), 1), device=device),
                )
            else:
                o_cl = model(v_mics_t, v_zeros_t, torch.zeros((len(v_spks_list), 256), device=device), torch.ones((len(v_spks_list), 1), device=device))
            zm = F.normalize(o_cl.z_emb[:, 15:, :].mean(dim=1), p=2, dim=-1).cpu().numpy()
        v_map = {s: zm[i] for i, s in enumerate(v_spks_list)}
        rng_e = random.Random(42)
        pos_c = [float(v_map[s] @ v_loo_cent[s]) for s in v_spks_list]
        neg_x, neg_s = [], []
        for s in v_spks_list:
            corp = s.split(":")[0]
            c1 = [x for x in v_spks_list if x.split(":")[0] != corp]
            c2 = [x for x in v_spks_list if x.split(":")[0] == corp and x != s]
            for o in rng_e.sample(c1, min(5, len(c1))):
                neg_x.append(float(v_map[s] @ v_loo_cent[o]))
            for o in rng_e.sample(c2, min(5, len(c2))):
                neg_s.append(float(v_map[s] @ v_loo_cent[o]))
        clean_x_eer, _ = compute_eer(np.array(pos_c), np.array(neg_x))
        clean_s_eer, _ = compute_eer(np.array(pos_c), np.array(neg_s))

        val_rep = evaluate_model_on_dataset(model, val_ds, device, batch_size=64, num_workers=2)
        st_eer = float(val_rep["frame_metrics"]["single_talk_frame_eer"])
        dt_eer = float(val_rep["frame_metrics"]["double_talk_frame_eer"])
        cos_eer = float(val_rep["frame_metrics"]["p_spk_cos_frame_eer"])
        clip_all = float(val_rep["clip_eer"]["owner_dt_vs_impostor_all"])
        clip_hard = float(val_rep["clip_eer"]["owner_dt_vs_impostor_hard"])
        dt_rec = float(val_rep["positive_fast_3hop"]["owner_dt_all"]["recall"])
        sh_rec = float(val_rep["positive_fast_3hop"]["owner_dt_short"]["recall"])
        imp_far = float(val_rep["negative_fast_3hop"]["impostor_dt_all"]["clip_far"])
        echo_same = float(val_rep["negative_fast_3hop"]["pure_echo_same_timbre_target"]["clip_far"])

        score = 0.45 * dt_eer + 0.20 * st_eer + 0.35 * clip_hard
        improved = score < best_score
        if improved:
            best_score = score
            torch.save(
                {
                    "format_version": 2,
                    "stage": f"stage_a_curriculum_{args.speaker_arch}",
                    "epoch": ep,
                    "model_config": cfg.to_dict(),
                    "model_state": model.state_dict(),
                    "decision_threshold": float(backbone_info.get("decision_threshold") or 0.55),
                    "target_decision_threshold": float(val_rep["operating_threshold"]),
                    "target_temperature": float(val_rep["calibrated_temperature"]),
                    "clean_pos": round(float(np.mean(pos_c)), 4),
                    "clean_cross_eer": round(clean_x_eer, 4),
                    "clean_same_eer": round(clean_s_eer, 4),
                    "val_m05_report": val_rep,
                },
                args.out_dir / "stage_a_best.pt",
            )
        rec = {
            "epoch": ep,
            "sec": round(time.perf_counter() - t0, 1),
            "aam": round(tot_aam / max(1, steps), 3),
            "nce": round(tot_nce / max(1, steps), 3),
            "deecho": round(tot_deecho / max(1, steps), 3),
            "clean_pos": round(float(np.mean(pos_c)), 3),
            "clean_x_eer": round(clean_x_eer, 4),
            "clean_s_eer": round(clean_s_eer, 4),
            "m05_st_eer": round(st_eer, 4),
            "m05_dt_eer": round(dt_eer, 4),
            "m05_cos_eer": round(cos_eer, 4),
            "m05_clip_all": round(clip_all, 4),
            "m05_clip_hard": round(clip_hard, 4),
            "m05_owner_dt_rec": round(dt_rec, 4),
            "m05_short_dt_rec": round(sh_rec, 4),
            "m05_imp_far": round(imp_far, 4),
            "m05_echo_same": round(echo_same, 4),
        }
        history.append(rec)
        print(
            f"[StageA-F ep {ep:02d}] {rec['sec']:5.1f}s aam={rec['aam']:.2f} nce={rec['nce']:.2f} de={rec['deecho']:.2f} | "
            f"Clean(pos={rec['clean_pos']:.3f} X={clean_x_eer*100:4.1f}% S={clean_s_eer*100:4.1f}%) | "
            f"M05 ST={st_eer*100:5.2f}% DT={dt_eer*100:5.2f}% cos={cos_eer*100:5.2f}% "
            f"cEER={clip_all*100:4.1f}/{clip_hard*100:4.1f}% Rec={dt_rec:.3f}(sh={sh_rec:.3f})@Imp={imp_far:.3f} Echo={echo_same:.3f} "
            f"{'*BEST*' if improved else ''}",
            flush=True,
        )

    (args.out_dir / "stage_a_history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
