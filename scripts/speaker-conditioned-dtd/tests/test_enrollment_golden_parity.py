from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from wespeaker_extractor import (
    WeSpeakerExtractor,
    WindowQualityConfig,
    compute_kaldi_fbank,
    normalized_mean,
    streaming_hop_samples,
    streaming_window_samples,
)

TORCHAUDIO_VEC_DIR = Path(r"E:\Projects\voicebox\scripts\wespeaker-onnx-validation\outputs\vectors")
CS_GOLDEN_DIR = Path(
    r"C:\Users\muyi\.gemini\antigravity\brain\988c744c-7a24-424f-8388-a4ca9190794d\scratch\csharp-wespeaker-parity"
)
CS_GOLDEN_JSON = CS_GOLDEN_DIR / "cs_golden.json"
CS_CLIPS_DIR = CS_GOLDEN_DIR / "clips"


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64)))


class WeSpeakerEnrollmentGoldenParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.extractor = WeSpeakerExtractor(verify_sha256=True, intra_op_threads=1)

    def test_torchaudio_reference_vectors_parity(self) -> None:
        if not TORCHAUDIO_VEC_DIR.exists():
            self.skipTest("Reference vector directory not found.")
        meta = json.loads((TORCHAUDIO_VEC_DIR / "meta.json").read_text(encoding="utf-8"))
        for stem in ("spk1_snt1", "spk1_snt2", "spk2_snt1"):
            wav, sr = sf.read(str(TORCHAUDIO_VEC_DIR / f"{stem}.wav"), dtype="float32")
            self.assertEqual(sr, 16000)
            ref_fbank = np.fromfile(TORCHAUDIO_VEC_DIR / f"{stem}.fbank.bin", dtype=np.float32).reshape(-1, 80)
            ref_cmn = np.fromfile(TORCHAUDIO_VEC_DIR / f"{stem}.cmn.bin", dtype=np.float32).reshape(-1, 80)
            ref_emb = np.fromfile(TORCHAUDIO_VEC_DIR / f"{stem}.embedding.bin", dtype=np.float32)
            ref_emb_norm = ref_emb / np.linalg.norm(ref_emb)

            py_fbank = compute_kaldi_fbank(wav, apply_cmn=False)
            py_cmn = compute_kaldi_fbank(wav, apply_cmn=True)
            py_emb = self.extractor.extract_embedding_whole(wav)

            fbank_diff = np.abs(py_fbank - ref_fbank)
            cmn_diff = np.abs(py_cmn - ref_cmn)
            emb_cos = cosine_sim(py_emb, ref_emb_norm)
            emb_max = float(np.max(np.abs(py_emb - ref_emb_norm)))

            print(
                f"[torchaudio/{stem}] fbank_max={fbank_diff.max():.2e} fbank_mean={fbank_diff.mean():.2e} "
                f"cmn_max={cmn_diff.max():.2e} emb_cos={emb_cos:.8f} emb_max={emb_max:.2e}"
            )
            self.assertLess(float(fbank_diff.max()), 1e-3)
            self.assertLess(float(fbank_diff.mean()), 1e-5)
            self.assertGreaterEqual(emb_cos, 0.99999)
            self.assertLess(emb_max, 1e-4)

    def test_csharp_extract_enroll_and_profile_evaluator_parity(self) -> None:
        if not CS_GOLDEN_JSON.exists():
            self.skipTest(f"C# golden vectors not generated yet: {CS_GOLDEN_JSON}")
        payload = json.loads(CS_GOLDEN_JSON.read_text(encoding="utf-8"))
        clips = payload["clips"]
        self.assertGreaterEqual(len(clips), 20)

        q_cfg = WindowQualityConfig(min_frame_rms=0.005, min_speech_ratio=0.5, max_clipping_ratio=0.002, max_dc_offset=0.02)
        py_profile_segs: list[np.ndarray] = []

        worst_fbank_max = 0.0
        worst_fbank_mean = 0.0
        min_whole_cos = 1.0
        worst_whole_max = 0.0
        min_enroll500_cos = 1.0
        worst_enroll500_max = 0.0
        min_enroll2000_cos = 1.0
        worst_enroll2000_max = 0.0
        min_eval_cos = 1.0
        worst_eval_max = 0.0

        for item in clips:
            name = item["name"]
            samples = np.fromfile(CS_CLIPS_DIR / f"{name}.f32", dtype=np.float32)
            self.assertEqual(item["streamingWindowSamples500"], streaming_window_samples(500))
            self.assertEqual(item["streamingHopSamples500"], streaming_hop_samples(200))

            # 1. Raw FBank vs C# StreamingWeSpeakerFbank
            cs_fbank = np.fromfile(CS_CLIPS_DIR / f"{name}.cs_fbank.f32", dtype=np.float32).reshape(-1, 80)
            py_fbank = compute_kaldi_fbank(samples, apply_cmn=False)
            self.assertEqual(py_fbank.shape, cs_fbank.shape, f"FBank shape mismatch on {name}")
            fd = np.abs(py_fbank - cs_fbank)
            worst_fbank_max = max(worst_fbank_max, float(fd.max()))
            worst_fbank_mean = max(worst_fbank_mean, float(fd.mean()))

            # 2. ExtractEmbedding vs C# WeSpeakerService.ExtractEmbedding
            cs_whole = np.asarray(item["extractEmbedding"], dtype=np.float32)
            py_whole = self.extractor.extract_embedding_whole(samples)
            c_whole = cosine_sim(py_whole, cs_whole)
            m_whole = float(np.max(np.abs(py_whole - cs_whole)))
            min_whole_cos = min(min_whole_cos, c_whole)
            worst_whole_max = max(worst_whole_max, m_whole)

            # 3. Enroll(500ms) vs C# WeSpeakerService.Enroll(WindowMs=500)
            cs_e500 = np.asarray(item["enroll500"], dtype=np.float32)
            py_e500 = self.extractor.enroll_sliding_window(samples, window_ms=500)
            c_e500 = cosine_sim(py_e500, cs_e500)
            m_e500 = float(np.max(np.abs(py_e500 - cs_e500)))
            min_enroll500_cos = min(min_enroll500_cos, c_e500)
            worst_enroll500_max = max(worst_enroll500_max, m_e500)

            # 4. Enroll(2000ms) vs C# WeSpeakerService.Enroll(WindowMs=2000)
            cs_e2000 = np.asarray(item["enroll2000"], dtype=np.float32)
            py_e2000 = self.extractor.enroll_sliding_window(samples, window_ms=2000)
            c_e2000 = cosine_sim(py_e2000, cs_e2000)
            m_e2000 = float(np.max(np.abs(py_e2000 - cs_e2000)))
            min_enroll2000_cos = min(min_enroll2000_cos, c_e2000)
            worst_enroll2000_max = max(worst_enroll2000_max, m_e2000)

            # 5. SpeakerEnrollmentQualityEvaluator (500ms / 200ms eligible windows -> NormalizedMean)
            py_wins = self.extractor.extract_window_embeddings(samples, window_ms=500, hop_ms=200, quality_cfg=q_cfg, enforce_quality=True)
            self.assertEqual(len(py_wins), item["evaluatorWindowCount"], f"Eligible window count mismatch on {name}")
            if item["evaluatorSegmentEmbedding"] is not None:
                cs_seg = np.asarray(item["evaluatorSegmentEmbedding"], dtype=np.float32)
                py_seg = normalized_mean(py_wins)
                c_seg = cosine_sim(py_seg, cs_seg)
                m_seg = float(np.max(np.abs(py_seg - cs_seg)))
                min_eval_cos = min(min_eval_cos, c_seg)
                worst_eval_max = max(worst_eval_max, m_seg)
                if name.startswith("profile_seg_"):
                    py_profile_segs.append(py_seg)

        cs_centroid = np.asarray(payload["profileCentroid"], dtype=np.float32)
        py_centroid = normalized_mean(py_profile_segs)
        centroid_cos = cosine_sim(py_centroid, cs_centroid)
        centroid_max = float(np.max(np.abs(py_centroid - cs_centroid)))

        summary = {
            "clip_count": len(clips),
            "fbank_worst_max_abs": worst_fbank_max,
            "fbank_worst_mean_abs": worst_fbank_mean,
            "extract_whole_min_cos": min_whole_cos,
            "extract_whole_worst_max_abs": worst_whole_max,
            "enroll_500ms_min_cos": min_enroll500_cos,
            "enroll_500ms_worst_max_abs": worst_enroll500_max,
            "enroll_2000ms_min_cos": min_enroll2000_cos,
            "enroll_2000ms_worst_max_abs": worst_enroll2000_max,
            "evaluator_w500_min_cos": min_eval_cos,
            "evaluator_w500_worst_max_abs": worst_eval_max,
            "profile_centroid_cos": centroid_cos,
            "profile_centroid_max_abs": centroid_max,
        }
        print("C# GOLDEN PARITY SUMMARY:", json.dumps(summary, indent=2))

        self.assertLess(worst_fbank_max, 1e-3)
        self.assertLess(worst_fbank_mean, 1e-5)
        self.assertGreaterEqual(min_whole_cos, 0.99999)
        self.assertLess(worst_whole_max, 1e-4)
        self.assertGreaterEqual(min_enroll500_cos, 0.9999)
        self.assertLess(worst_enroll500_max, 5e-4)
        self.assertGreaterEqual(min_enroll2000_cos, 0.9999)
        self.assertLess(worst_enroll2000_max, 5e-4)
        self.assertGreaterEqual(min_eval_cos, 0.9999)
        self.assertLess(worst_eval_max, 5e-4)
        self.assertGreaterEqual(centroid_cos, 0.9999)
        self.assertLess(centroid_max, 5e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
