from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

DEFAULT_WESPEAKER_MODEL = Path(
    r"E:\Projects\voicebox\src\Components\VoiceBox.Speaker.WeSpeaker\runtimes\models\speaker\wespeaker\cnceleb_resnet34.onnx"
)
EXPECTED_WESPEAKER_SHA256 = "78817ca21a9707ad886d50745162231027a09c997fbf2ecf741c5d8ff4db1bf8"

SAMPLE_RATE = 16000
FRAME_LENGTH = 400  # 25 ms
FRAME_SHIFT = 160  # 10 ms
FFT_SIZE = 512
NUM_MEL_BINS = 80
LOW_FREQ_HZ = 20.0
HIGH_FREQ_HZ = SAMPLE_RATE / 2.0
PREEMPHASIS = 0.97
WAVEFORM_SCALE = 32768.0
LOG_FLOOR = float(np.float32(1.1920929e-7))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def samples_to_frames(num_samples: int) -> int:
    if num_samples < FRAME_LENGTH:
        return 0
    return (num_samples - FRAME_LENGTH) // FRAME_SHIFT + 1


def streaming_window_samples(window_ms: int, sample_rate: int = SAMPLE_RATE) -> int:
    """Matches WeSpeakerService.StreamingWindowSamples exactly (e.g. 500ms -> 48 frames -> 7920 samples)."""
    window_frames = samples_to_frames(sample_rate * window_ms // 1000)
    if window_frames <= 0:
        return 0
    return (window_frames - 1) * FRAME_SHIFT + FRAME_LENGTH


def streaming_hop_samples(hop_ms: int, sample_rate: int = SAMPLE_RATE) -> int:
    """Matches WeSpeakerService.StreamingHopSamples exactly."""
    hop_frames = max(1, (sample_rate * hop_ms // 1000) // FRAME_SHIFT)
    return hop_frames * FRAME_SHIFT


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.sqrt(np.sum(arr * arr)))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("Cannot L2-normalize zero or non-finite vector.")
    return (arr / norm).astype(np.float32)


def normalized_mean(embeddings: list[np.ndarray] | np.ndarray) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float64)
    if arr.ndim == 1:
        return l2_normalize(arr)
    if arr.shape[0] == 0:
        raise ValueError("Cannot compute normalized_mean of empty embedding sequence.")
    return l2_normalize(np.sum(arr, axis=0))


def _mel_scale(freq: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(freq, dtype=np.float32) / 700.0)


def _build_hamming_window(length: int = FRAME_LENGTH) -> np.ndarray:
    idx = np.arange(length, dtype=np.float64)
    return (0.54 - 0.46 * np.cos(2.0 * np.pi * idx / (length - 1))).astype(np.float32)


def _build_mel_filterbank(
    num_bins: int = NUM_MEL_BINS,
    fft_size: int = FFT_SIZE,
    sample_rate: int = SAMPLE_RATE,
    low_freq: float = LOW_FREQ_HZ,
    high_freq: float = HIGH_FREQ_HZ,
) -> np.ndarray:
    """Matches StreamingWeSpeakerFbank.ComputeMelFilters exactly (256 bins, float32)."""
    num_fft_bins = fft_size // 2  # 256 (0..255, matching C# numFftBins = FftSize / 2)
    fft_bin_width = np.float32(sample_rate) / np.float32(fft_size)
    mel_low = np.float32(_mel_scale(low_freq))
    mel_high = np.float32(_mel_scale(high_freq))
    mel_delta = (mel_high - mel_low) / np.float32(num_bins + 1)

    freqs = np.arange(num_fft_bins, dtype=np.float32) * fft_bin_width
    mels = np.asarray(_mel_scale(freqs), dtype=np.float32)

    filters = np.zeros((num_fft_bins, num_bins), dtype=np.float32)
    for b in range(num_bins):
        left = mel_low + np.float32(b) * mel_delta
        center = mel_low + np.float32(b + 1) * mel_delta
        right = mel_low + np.float32(b + 2) * mel_delta
        up = (mels - left) / (center - left)
        down = (right - mels) / (right - center)
        weight = np.where((mels > left) & (mels < right), np.where(mels <= center, up, down), 0.0)
        filters[:, b] = weight.astype(np.float32)
    return filters


_HAMMING_WINDOW = _build_hamming_window()
_MEL_FILTERBANK = _build_mel_filterbank()


def compute_kaldi_fbank(
    samples: np.ndarray,
    *,
    apply_cmn: bool = False,
    remove_dc_offset: bool = True,
    preemphasis: float = PREEMPHASIS,
    waveform_scale: float = WAVEFORM_SCALE,
) -> np.ndarray:
    """Pure NumPy Kaldi Hamming log-mel FBank matching StreamingWeSpeakerFbank.cs."""
    wav = np.asarray(samples, dtype=np.float32).reshape(-1)
    num_frames = samples_to_frames(wav.shape[0])
    if num_frames <= 0:
        return np.empty((0, NUM_MEL_BINS), dtype=np.float32)

    # Frame view via stride_tricks (zero copy) then materialize float32 frames scaled by 32768
    stride = wav.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        wav,
        shape=(num_frames, FRAME_LENGTH),
        strides=(stride * FRAME_SHIFT, stride),
    ).astype(np.float32, copy=True)
    frames *= np.float32(waveform_scale)

    if remove_dc_offset:
        frames -= frames.mean(axis=1, keepdims=True)

    if preemphasis != 0.0:
        coef = np.float32(preemphasis)
        prev = np.empty_like(frames)
        prev[:, 0] = frames[:, 0]
        prev[:, 1:] = frames[:, :-1]
        frames -= coef * prev

    frames *= _HAMMING_WINDOW[None, :]

    spec = np.fft.rfft(frames, n=FFT_SIZE, axis=1)[:, : FFT_SIZE // 2]
    power = (spec.real.astype(np.float32) ** 2) + (spec.imag.astype(np.float32) ** 2)
    mel_energy = power @ _MEL_FILTERBANK
    feats = np.log(np.maximum(mel_energy, np.float32(LOG_FLOOR))).astype(np.float32)
    if apply_cmn:
        feats = apply_cmn_inplace(feats)
    return feats


def apply_cmn_inplace(feats: np.ndarray) -> np.ndarray:
    """Matches WeSpeakerService.ApplyCmnInPlace (float64 accumulation -> float32 mean subtraction)."""
    mean = feats.mean(axis=0, dtype=np.float64, keepdims=True).astype(np.float32)
    feats -= mean
    return feats


@dataclass(frozen=True)
class WindowQualityConfig:
    min_frame_rms: float = 0.005
    min_speech_ratio: float = 0.5
    max_clipping_ratio: float = 0.002
    max_dc_offset: float = 0.02
    clipping_level: float = 0.995
    frame_samples: int = 160  # 10 ms at 16 kHz


def is_window_eligible(window: np.ndarray, cfg: WindowQualityConfig | None = None) -> bool:
    """Matches VoiceBox.Assistant.Modules.Speaker.Policies.SpeakerWindowQualityEvaluator."""
    c = cfg or WindowQualityConfig()
    w = np.asarray(window, dtype=np.float32).reshape(-1)
    if w.size == 0 or not np.all(np.isfinite(w)):
        return False
    rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
    if rms < c.min_frame_rms:
        return False
    dc = abs(float(np.mean(w.astype(np.float64))))
    if dc > c.max_dc_offset:
        return False
    clip_ratio = float(np.mean(np.abs(w) >= c.clipping_level))
    if clip_ratio > c.max_clipping_ratio:
        return False

    # 10ms frame energy speech ratio (matching CountSpeechSamples in SpeakerWindowQualityEvaluator.cs)
    n_frames = w.size // c.frame_samples
    if n_frames == 0:
        return rms >= c.min_frame_rms
    usable = w[: n_frames * c.frame_samples].reshape(n_frames, c.frame_samples)
    frame_rms = np.sqrt(np.mean(usable.astype(np.float64) ** 2, axis=1))
    speech_samples = int(np.sum(frame_rms >= c.min_frame_rms)) * c.frame_samples
    rem = w[n_frames * c.frame_samples :]
    if rem.size > 0:
        rem_rms = float(np.sqrt(np.mean(rem.astype(np.float64) ** 2)))
        if rem_rms >= c.min_frame_rms:
            speech_samples += int(rem.size)
    speech_ratio = speech_samples / float(w.size)
    return speech_ratio >= c.min_speech_ratio


class WeSpeakerExtractor:
    """Thread/process-safe single-thread CPU ORT WeSpeaker extractor matching C# production contracts."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_WESPEAKER_MODEL,
        *,
        verify_sha256: bool = True,
        intra_op_threads: int = 1,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"WeSpeaker ONNX model not found: {self.model_path}")
        if verify_sha256:
            actual = sha256_file(self.model_path)
            if actual.lower() != EXPECTED_WESPEAKER_SHA256:
                raise ValueError(f"WeSpeaker SHA-256 mismatch: expected {EXPECTED_WESPEAKER_SHA256}, got {actual}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def run_features(self, feats: np.ndarray) -> np.ndarray:
        """Run ONNX on [frames, 80] float32 features and return L2-normalized [256] float32 embedding."""
        if feats.ndim != 2 or feats.shape[1] != NUM_MEL_BINS or feats.shape[0] <= 0:
            raise ValueError(f"Invalid fbank feature shape: {feats.shape}")
        inp = np.ascontiguousarray(feats[None, :, :], dtype=np.float32)
        emb = self.session.run([self.output_name], {self.input_name: inp})[0][0]
        return l2_normalize(emb)

    def run_features_batch(self, feats_batch: np.ndarray) -> np.ndarray:
        """Run ONNX on [B, frames, 80] float32 features and return L2-normalized [B, 256] float32 embeddings."""
        if feats_batch.ndim != 3 or feats_batch.shape[2] != NUM_MEL_BINS or feats_batch.shape[0] <= 0:
            raise ValueError(f"Invalid batched fbank shape: {feats_batch.shape}")
        inp = np.ascontiguousarray(feats_batch, dtype=np.float32)
        embs = self.session.run([self.output_name], {self.input_name: inp})[0]
        norms = np.linalg.norm(embs.astype(np.float64), axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        return (embs.astype(np.float64) / norms).astype(np.float32)

    def extract_embedding_whole(self, samples: np.ndarray) -> np.ndarray:
        """Path 1: Matches C# WeSpeakerService.ExtractEmbedding (whole-segment CMN -> single ONNX run)."""
        feats = compute_kaldi_fbank(samples, apply_cmn=True)
        if feats.shape[0] <= 0:
            raise ValueError(f"Audio too short ({len(samples)} samples < {FRAME_LENGTH}).")
        return self.run_features(feats)

    def enroll_sliding_window(self, samples: np.ndarray, *, window_ms: int = 500) -> np.ndarray:
        """Path 2: Matches C# WeSpeakerService.Enroll (half-window sliding over window_frames + per-window CMN)."""
        feats = compute_kaldi_fbank(samples, apply_cmn=True)
        frames = feats.shape[0]
        if frames <= 0:
            raise ValueError(f"Audio too short ({len(samples)} samples < {FRAME_LENGTH}).")
        window_samples = int(SAMPLE_RATE * window_ms // 1000)
        window_frames = samples_to_frames(window_samples)
        if frames <= window_frames:
            return self.run_features(feats)

        step = max(1, window_frames // 2)
        last = frames - window_frames
        embs: list[np.ndarray] = []
        start = 0
        while True:
            s = min(start, last)
            sub = feats[s : s + window_frames].copy()
            apply_cmn_inplace(sub)
            embs.append(self.run_features(sub))
            if s == last:
                break
            start += step
        return normalized_mean(embs)

    def extract_window_embeddings(
        self,
        samples: np.ndarray,
        *,
        window_ms: int = 500,
        hop_ms: int = 200,
        quality_cfg: WindowQualityConfig | None = None,
        enforce_quality: bool = True,
    ) -> list[np.ndarray]:
        """Path 3a: Matches C# SpeakerEnrollmentQualityEvaluator.ExtractWindowEmbeddings."""
        wav = np.asarray(samples, dtype=np.float32).reshape(-1)
        window_samples = streaming_window_samples(window_ms)
        hop_samples = max(1, streaming_hop_samples(hop_ms))
        if window_samples < FRAME_LENGTH:
            return []

        embs: list[np.ndarray] = []
        if wav.size < window_samples:
            if wav.size >= FRAME_LENGTH and (not enforce_quality or is_window_eligible(wav, quality_cfg)):
                embs.append(self.extract_embedding_whole(wav))
            return embs

        win_feats: list[np.ndarray] = []
        for start in range(0, wav.size - window_samples + 1, hop_samples):
            sl = wav[start : start + window_samples]
            if not enforce_quality or is_window_eligible(sl, quality_cfg):
                f = compute_kaldi_fbank(sl, apply_cmn=True)
                if f.shape[0] > 0:
                    win_feats.append(f)
        if not win_feats:
            return []
        batch_embs = self.run_features_batch(np.stack(win_feats, axis=0))
        return [batch_embs[i] for i in range(batch_embs.shape[0])]

    def extract_segment_embedding_w500(
        self,
        samples: np.ndarray,
        *,
        window_ms: int = 500,
        hop_ms: int = 200,
        quality_cfg: WindowQualityConfig | None = None,
        fallback_to_unfiltered: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Path 3b: Production C# enrollment segment embedding (500ms hop-aligned windows -> NormalizedMean)."""
        embs = self.extract_window_embeddings(
            samples,
            window_ms=window_ms,
            hop_ms=hop_ms,
            quality_cfg=quality_cfg,
            enforce_quality=True,
        )
        if not embs and fallback_to_unfiltered:
            embs = self.extract_window_embeddings(
                samples,
                window_ms=window_ms,
                hop_ms=hop_ms,
                quality_cfg=quality_cfg,
                enforce_quality=False,
            )
        if not embs:
            return self.extract_embedding_whole(samples), 1
        return normalized_mean(embs), len(embs)


def build_clean_speaker_centroid(
    segment_embeddings: np.ndarray,
    *,
    min_cosine_to_medoid: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """Outlier-filtered speaker centroid (returns centroid [256] and boolean keep mask)."""
    embs = np.asarray(segment_embeddings, dtype=np.float32)
    if embs.ndim != 2 or embs.shape[0] == 0:
        raise ValueError(f"Expected [N, D] embeddings, got {embs.shape}")
    if embs.shape[0] <= 2:
        return normalized_mean(embs), np.ones(embs.shape[0], dtype=bool)

    sim = embs @ embs.T
    # Medoid = item with highest mean cosine similarity to all others
    agreement = (sim.sum(axis=1) - 1.0) / float(embs.shape[0] - 1)
    medoid_idx = int(np.argmax(agreement))
    # Compute initial median centroid around medoid-consistent cluster
    to_medoid = sim[:, medoid_idx]
    keep = to_medoid >= min_cosine_to_medoid
    if not np.any(keep):
        keep[medoid_idx] = True
    centroid = normalized_mean(embs[keep])
    # Second pass against clean centroid
    to_centroid = embs @ centroid
    keep2 = to_centroid >= min_cosine_to_medoid
    if np.sum(keep2) >= 1:
        keep = keep2
        centroid = normalized_mean(embs[keep])
    return centroid, keep
