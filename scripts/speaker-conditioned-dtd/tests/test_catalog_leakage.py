from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_speaker_catalog import FORBIDDEN_PATH_TOKENS, assert_zero_leakage

FULL_CATALOG = Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\catalog\speaker_catalog.json")
FULL_SUMMARY = Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\catalog\catalog_summary.json")
POC_CATALOG = Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\poc_catalog\speaker_catalog.json")


class CatalogLeakageTests(unittest.TestCase):
    def _check_catalog(self, path: Path) -> dict:
        self.assertTrue(path.is_file(), f"Catalog missing: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        speakers = data["speakers"]
        audit = assert_zero_leakage(speakers)
        self.assertTrue(audit["zero_speaker_overlap"])
        self.assertTrue(audit["zero_file_overlap"])
        self.assertTrue(audit["zero_ramc_session_overlap"])
        self.assertTrue(audit["zero_but_room_overlap"])

        # Verify no singing/advertisement in CN-Celeb and no forbidden KWS/acceptance paths
        for spk_id, info in speakers.items():
            for u in info["utterances"] + info["short_utterances"]:
                low = u["path"].lower()
                for tok in FORBIDDEN_PATH_TOKENS:
                    self.assertNotIn(tok, low, f"Forbidden token {tok} in {spk_id}: {u['path']}")
                if info["corpus"] in ("cnceleb1", "cnceleb2"):
                    self.assertNotIn(u.get("genre"), ("singing", "advertisement"))
        return speakers

    def test_full_catalog_zero_leakage_and_scale(self) -> None:
        speakers = self._check_catalog(FULL_CATALOG)
        summary = json.loads(FULL_SUMMARY.read_text(encoding="utf-8"))
        splits = summary["leakage_audit"]["speakers_per_split"]
        self.assertGreaterEqual(splits["train"], 3400)
        self.assertGreaterEqual(splits["validation"], 180)
        self.assertGreaterEqual(splits["test"], 200)
        self.assertGreaterEqual(summary["short_utterances_per_split"]["train"], 10000)

    def test_poc_catalog_zero_leakage_and_partners(self) -> None:
        speakers = self._check_catalog(POC_CATALOG)
        ramc_with_partners = [s for s in speakers.values() if s["corpus"] == "magicdata_ramc" and s["partners"]]
        self.assertGreaterEqual(len(ramc_with_partners), 40)


if __name__ == "__main__":
    unittest.main(verbosity=2)
