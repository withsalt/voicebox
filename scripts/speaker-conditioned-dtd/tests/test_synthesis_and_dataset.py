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

from acoustic_synthesis import NUM_FRAMES, SEQUENCE_SAMPLES, active_rms, decode_rle
from speaker_dtd_dataset import SpeakerDtdDataset

POC_ROOT = Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\poc_data")
POC_EMB_DIR = Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\poc_embeddings")


class SynthesisAndDatasetTests(unittest.TestCase):
    def test_poc_materialized_4ch_semantics_and_dataset_loader(self) -> None:
        summary_path = POC_ROOT / "dataset_summary.json"
        if not summary_path.is_file():
            self.skipTest(f"PoC dataset not materialized yet: {summary_path}")

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertEqual(summary["channels"], 4)
        train_meta = summary["splits"]["train"]
        val_meta = summary["splits"]["validation"]
        self.assertGreaterEqual(train_meta["count"], 3000)
        self.assertGreaterEqual(val_meta["count"], 500)

        # Verify all 8 scenarios exist in both train and validation
        expected_scenarios = {
            "owner_dt",
            "same_timbre_owner_dt",
            "impostor_dt",
            "single_talk",
            "relay_overlap",
            "pure_echo",
            "pure_noise",
            "uncond_aec",
        }
        self.assertEqual(set(train_meta["scenario_counts"].keys()), expected_scenarios)
        self.assertEqual(set(val_meta["scenario_counts"].keys()), expected_scenarios)

        # Spot-check 60 clips across train & val for 4-ch shape, finiteness, label-channel semantics & leave-one-out
        for split, is_train in (("train", True), ("validation", False)):
            ds = SpeakerDtdDataset(POC_ROOT / "manifests" / f"{split}.jsonl", POC_EMB_DIR, is_train=is_train)
            step = max(1, len(ds) // 30)
            checked = 0
            for i in range(0, len(ds), step):
                row = ds.rows[i]
                sig, sr = sf.read(row["wav_path"], dtype="float32", always_2d=True)
                self.assertEqual(sr, 16000)
                self.assertEqual(sig.shape, (SEQUENCE_SAMPLES, 4))
                self.assertTrue(np.all(np.isfinite(sig)))

                mic, ren, near, tgt = sig.T
                scen = row["scenario"]
                y_near = decode_rle(row["y_near_rle"], NUM_FRAMES)
                y_tgt = decode_rle(row["y_target_rle"], NUM_FRAMES)
                # y_target MUST ALWAYS be a subset of y_near!
                self.assertTrue(np.all(y_tgt <= y_near + 1e-6), f"y_target > y_near on {split}[{i}] {scen}")

                if scen in ("pure_echo", "pure_noise"):
                    self.assertEqual(float(y_near.sum()), 0.0)
                    self.assertEqual(float(y_tgt.sum()), 0.0)
                    self.assertLess(float(np.max(np.abs(near))), 1e-4)
                    self.assertLess(float(np.max(np.abs(tgt))), 1e-4)
                elif scen == "impostor_dt":
                    self.assertEqual(float(y_tgt.sum()), 0.0)
                    self.assertLess(float(np.max(np.abs(tgt))), 1e-4)
                    self.assertGreater(active_rms(near), 1e-4)
                elif scen in ("owner_dt", "same_timbre_owner_dt"):
                    self.assertGreater(float(y_tgt.sum()), 0.0)
                    self.assertGreater(active_rms(tgt), 1e-4)

                # Test __getitem__ tensor shapes & speaker_embedding unit norm
                item = ds[i]
                self.assertEqual(tuple(item["microphone"].shape), (SEQUENCE_SAMPLES,))
                self.assertEqual(tuple(item["y_near"].shape), (NUM_FRAMES,))
                self.assertEqual(tuple(item["y_target"].shape), (NUM_FRAMES,))
                emb_norm = float(item["speaker_embedding"].norm().item())
                if item["has_speaker"].item() > 0.5:
                    self.assertAlmostEqual(emb_norm, 1.0, places=3)
                else:
                    self.assertEqual(emb_norm, 0.0)
                checked += 1
            print(f"[test_synthesis:{split}] checked {checked} stratified samples OK")


if __name__ == "__main__":
    unittest.main(verbosity=2)
