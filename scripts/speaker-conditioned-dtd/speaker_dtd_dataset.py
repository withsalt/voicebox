from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import butter, lfilter
from torch.utils.data import Dataset

from acoustic_synthesis import (
    NUM_FRAMES,
    SEQUENCE_SAMPLES,
    SynthesisPools,
    decode_rle,
    load_synthesis_pools,
    synthesize_example,
    synthesize_example_dual,
)

_HPF_B, _HPF_A = butter(2, 140.0 / 8000.0, btype="highpass")

SCENARIO_TO_ID = {
    "owner_dt": 0,
    "same_timbre_owner_dt": 1,
    "impostor_dt": 2,
    "single_talk": 3,
    "relay_overlap": 4,
    "pure_echo": 5,
    "pure_noise": 6,
    "uncond_aec": 7,
}


def load_train_speaker_centroids(emb_dir: str | Path) -> tuple[np.ndarray, dict[str, int]]:
    """Load strictly TRAIN-split L2-normalized WeSpeaker centroids [N_train, 256] + speaker_id->train_cls map.

    Guarantees ZERO validation/test speaker centroids ever enter the training AAM-Softmax classifier!
    """
    emb_path = Path(emb_dir)
    idx_data = json.loads((emb_path / "embedding_index.json").read_text(encoding="utf-8"))
    all_centroids = np.load(emb_path / "speaker_centroids_w500.fp32.npy")
    train_spks = sorted(s for s, m in idx_data["speakers"].items() if m["split"] == "train")
    train_cls_map: dict[str, int] = {}
    rows: list[np.ndarray] = []
    for cls_i, spk_id in enumerate(train_spks):
        train_cls_map[spk_id] = cls_i
        g_idx = int(idx_data["speakers"][spk_id]["speaker_idx"])
        v = all_centroids[g_idx].astype(np.float64)
        v /= max(float(np.linalg.norm(v)), 1e-12)
        rows.append(v.astype(np.float32))
    if not rows:
        return np.zeros((0, 256), dtype=np.float32), {}
    return np.stack(rows, axis=0), train_cls_map


class SpeakerDtdDataset(Dataset):
    """Memory-safe Windows-spawn-friendly 4-ch Dataset with true leave-one-out multi-view 500ms enrollment."""

    def __init__(
        self,
        manifest_path: str | Path,
        emb_dir: str | Path,
        *,
        is_train: bool = True,
        seed: int = 20261218,
        train_cls_map: dict[str, int] | None = None,
    ):
        self.manifest_path = Path(manifest_path)
        self.emb_dir = Path(emb_dir)
        self.is_train = is_train
        self.base_seed = seed
        self.epoch = 0

        self.rows: list[dict[str, Any]] = []
        with self.manifest_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    self.rows.append(json.loads(line))

        idx_data = json.loads((self.emb_dir / "embedding_index.json").read_text(encoding="utf-8"))
        self.spk_slices: dict[str, tuple[int, int]] = {}
        self.spk_utt_pos: dict[str, dict[str, int]] = {}
        self.spk_idx_map: dict[str, int] = {}
        for spk_id, meta in idx_data["speakers"].items():
            s, e = int(meta["emb_slice"][0]), int(meta["emb_slice"][1])
            self.spk_slices[spk_id] = (s, e)
            self.spk_idx_map[spk_id] = int(meta["speaker_idx"])
            self.spk_utt_pos[spk_id] = {uid: i for i, uid in enumerate(meta["utt_ids"])}

        if train_cls_map is not None:
            self.train_cls_map = train_cls_map
        elif is_train:
            train_spks = sorted(s for s, m in idx_data["speakers"].items() if m["split"] == "train")
            self.train_cls_map = {s: i for i, s in enumerate(train_spks)}
        else:
            self.train_cls_map = {}

        self._w500: np.ndarray | None = None
        self._whole: np.ndarray | None = None
        self._aug: np.ndarray | None = None
        self._centroids: np.ndarray | None = None

    def _ensure_mmap(self) -> None:
        if self._w500 is None:
            self._w500 = np.load(self.emb_dir / "embeddings_w500.fp16.npy", mmap_mode="r")
            self._whole = np.load(self.emb_dir / "embeddings_whole.fp16.npy", mmap_mode="r")
            self._aug = np.load(self.emb_dir / "embeddings_aug.fp16.npy", mmap_mode="r")
            self._centroids = np.load(self.emb_dir / "speaker_centroids_w500.fp32.npy", mmap_mode="r")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.rows)

    def _sample_leave_one_out_embedding(
        self,
        spk_id: str,
        exclude_utt_ids: list[str],
        rng: np.random.Generator,
        *,
        for_teacher: bool = False,
    ) -> np.ndarray:
        self._ensure_mmap()
        assert self._w500 is not None and self._whole is not None and self._aug is not None
        if not spk_id or spk_id not in self.spk_slices:
            return np.zeros(256, dtype=np.float32)

        s, e = self.spk_slices[spk_id]
        n = e - s
        utt_pos = self.spk_utt_pos[spk_id]
        excl_local = {utt_pos[uid] for uid in exclude_utt_ids if uid in utt_pos}
        avail = [i for i in range(n) if i not in excl_local]
        if not avail:
            avail = list(range(n))

        if for_teacher or not self.is_train:
            if not self.is_train:
                k = min(4, len(avail))
                chosen_local = rng.choice(avail, size=k, replace=False) if len(avail) > k else np.array(avail, dtype=np.int64)
            else:
                chosen_local = np.array(avail, dtype=np.int64)
            vecs = np.asarray(self._w500[s + chosen_local], dtype=np.float32)
            mean_v = vecs.sum(axis=0, dtype=np.float64)
            norm = float(np.linalg.norm(mean_v))
            return (mean_v / max(norm, 1e-8)).astype(np.float32)

        k_choices = [1, 2, 3, 5]
        k = min(int(k_choices[int(rng.integers(0, len(k_choices)))]), len(avail))
        chosen_local = rng.choice(avail, size=k, replace=False)
        global_idx = s + chosen_local

        roll = float(rng.random())
        if roll < 0.55:
            vecs = np.asarray(self._w500[global_idx], dtype=np.float32)
        elif roll < 0.80:
            vecs = np.asarray(self._aug[global_idx], dtype=np.float32)
        else:
            vecs = np.asarray(self._whole[global_idx], dtype=np.float32)

        mean_v = vecs.sum(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(mean_v))
        emb = (mean_v / max(norm, 1e-8)).astype(np.float32)

        if rng.random() < 0.35:
            sigma = float(rng.uniform(0.015, 0.045))
            emb = emb + rng.normal(0.0, sigma, size=256).astype(np.float32)
            emb = (emb / max(float(np.linalg.norm(emb)), 1e-8)).astype(np.float32)
        return emb

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.rows[idx]
        sig, sr = sf.read(row["wav_path"], dtype="float32", always_2d=True)
        if sr != 16000 or sig.shape[0] != SEQUENCE_SAMPLES or sig.shape[1] not in (3, 4, 5):
            raise RuntimeError(f"Invalid WAV {row['wav_path']}: sr={sr}, shape={sig.shape}")

        mic = np.ascontiguousarray(sig[:, 0], dtype=np.float32)
        ren = np.ascontiguousarray(sig[:, 1], dtype=np.float32)
        n_ch = sig.shape[1]
        if n_ch in (3, 5):
            mic_after = np.ascontiguousarray(sig[:, 2], dtype=np.float32)
            has_aec = float(row.get("has_after_aec", 1.0))
            prop_near = (
                np.ascontiguousarray(np.clip(np.nan_to_num(lfilter(_HPF_B, _HPF_A, sig[:, 3]), nan=0.0), -0.98, 0.98), dtype=np.float32)
                if (self.is_train and n_ch == 5)
                else np.zeros(0, dtype=np.float32)
            )
        else:
            mic_after = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
            has_aec = 0.0
            prop_near = (
                np.ascontiguousarray(np.clip(np.nan_to_num(lfilter(_HPF_B, _HPF_A, sig[:, 2]), nan=0.0), -0.98, 0.98), dtype=np.float32)
                if self.is_train
                else np.zeros(0, dtype=np.float32)
            )

        has_spk = float(row["has_speaker"])
        rng_seed = self.base_seed + idx * 1009 + (self.epoch * 9_999_991 if self.is_train else 0)
        rng = np.random.default_rng(rng_seed)

        # Extra train-time random AEC fallback dropout (when loading materialized dual-tap WAVs!)
        if self.is_train and has_aec > 0.5 and float(rng.random()) < 0.12:
            has_aec = 0.0
            mic_after = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)

        excl_ids = list(row.get("target_utterance_ids", [])) + list(row.get("render_utterance_ids", []))
        target_spk = str(row.get("target_speaker_id", ""))
        impostor_spk = str(row.get("impostor_speaker_id", ""))

        if has_spk > 0.5 and target_spk:
            spk_emb = self._sample_leave_one_out_embedding(target_spk, excl_ids, rng, for_teacher=False)
            teacher_target = self._sample_leave_one_out_embedding(target_spk, excl_ids, rng, for_teacher=True)
        else:
            spk_emb = np.zeros(256, dtype=np.float32)
            teacher_target = np.zeros(256, dtype=np.float32)

        if has_spk > 0.5 and impostor_spk:
            teacher_impostor = self._sample_leave_one_out_embedding(impostor_spk, [], rng, for_teacher=True)
        else:
            teacher_impostor = np.zeros(256, dtype=np.float32)

        target_cls = self.train_cls_map.get(target_spk, -1) if self.is_train else -1
        impostor_cls = self.train_cls_map.get(impostor_spk, -1) if self.is_train else -1

        y_near = decode_rle(row["y_near_rle"], NUM_FRAMES)
        y_target = decode_rle(row["y_target_rle"], NUM_FRAMES)
        overlap = decode_rle(row["overlap_rle"], NUM_FRAMES)
        ambig_overlap = decode_rle(row["ambiguous_overlap_rle"], NUM_FRAMES)

        short_onset_mask = np.zeros(NUM_FRAMES, dtype=np.float32)
        for onset_f in row.get("short_onset_frames", []):
            f0 = max(0, min(NUM_FRAMES - 1, int(onset_f)))
            short_onset_mask[f0] = 1.0

        out_item = {
            "microphone": torch.from_numpy(mic),
            "render": torch.from_numpy(ren),
            "microphone_after_aec": torch.from_numpy(mic_after),
            "has_after_aec": torch.tensor([has_aec], dtype=torch.float32),
            "speaker_embedding": torch.from_numpy(spk_emb),
            "teacher_target_emb": torch.from_numpy(teacher_target),
            "teacher_impostor_emb": torch.from_numpy(teacher_impostor),
            "target_train_cls": torch.tensor(target_cls, dtype=torch.long),
            "impostor_train_cls": torch.tensor(impostor_cls, dtype=torch.long),
            "has_speaker": torch.tensor([has_spk], dtype=torch.float32),
            "y_near": torch.from_numpy(y_near),
            "y_target": torch.from_numpy(y_target),
            "overlap_mask": torch.from_numpy(overlap),
            "ambiguous_overlap_mask": torch.from_numpy(ambig_overlap),
            "short_onset_mask": torch.from_numpy(short_onset_mask),
            "scenario_id": torch.tensor(SCENARIO_TO_ID[row["scenario"]], dtype=torch.long),
            "has_short": torch.tensor(1.0 if row.get("has_short_utterance") else 0.0, dtype=torch.float32),
            "ser_db": torch.tensor(float(row.get("ser_db", 0.0)), dtype=torch.float32),
        }
        if self.is_train and prop_near.size == SEQUENCE_SAMPLES:
            out_item["prop_nearend"] = torch.from_numpy(prop_near)
        return out_item


class OnlineSpeakerDtdDataset(Dataset):
    """Infinite non-repeating 8s 4-ch online acoustic synthesis dataset (ZERO fixed-WAV memorization!).

    Lazily loads strictly train-split pools inside each worker so Windows spawn pickle cost is ~0 bytes.
    """

    def __init__(
        self,
        catalog_path: str | Path,
        emb_dir: str | Path,
        v5_manifests_dir: str | Path,
        *,
        samples_per_epoch: int = 12000,
        seed: int = 20261219,
        train_cls_map: dict[str, int] | None = None,
        dual_tap: bool = False,
        causal_hw_prob: float = 0.78,
        aec_frontend: str = "linear_pbfdaf",
    ):
        self.catalog_path = Path(catalog_path)
        self.emb_dir = Path(emb_dir)
        self.v5_manifests_dir = Path(v5_manifests_dir)
        self.samples_per_epoch = int(samples_per_epoch)
        self.base_seed = int(seed)
        self.dual_tap = bool(dual_tap)
        self.causal_hw_prob = float(causal_hw_prob)
        self.aec_frontend = str(aec_frontend)
        self.epoch = 0

        idx_data = json.loads((self.emb_dir / "embedding_index.json").read_text(encoding="utf-8"))
        self.spk_slices: dict[str, tuple[int, int]] = {}
        self.spk_utt_pos: dict[str, dict[str, int]] = {}
        for spk_id, meta in idx_data["speakers"].items():
            if meta["split"] != "train":
                continue
            self.spk_slices[spk_id] = (int(meta["emb_slice"][0]), int(meta["emb_slice"][1]))
            self.spk_utt_pos[spk_id] = {uid: i for i, uid in enumerate(meta["utt_ids"])}

        if train_cls_map is not None:
            self.train_cls_map = train_cls_map
        else:
            train_spks = sorted(self.spk_slices.keys())
            self.train_cls_map = {s: i for i, s in enumerate(train_spks)}

        self._pools: SynthesisPools | None = None
        self._w500: np.ndarray | None = None
        self._whole: np.ndarray | None = None
        self._aug: np.ndarray | None = None

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _ensure_worker_state(self) -> None:
        if self._pools is None:
            pools = load_synthesis_pools(
                self.catalog_path,
                self.emb_dir / "embedding_index.json",
                self.v5_manifests_dir,
                split="train",
            )
            # Prune non-train speakers from in-worker dict to cut RAM & assert zero val/test leakage
            train_set = set(pools.split_speakers)
            pools.speakers = {k: v for k, v in pools.speakers.items() if k in train_set}
            pools.emb_meta = {k: v for k, v in pools.emb_meta.items() if k in train_set}
            self._pools = pools
        if self._w500 is None:
            self._w500 = np.load(self.emb_dir / "embeddings_w500.fp16.npy", mmap_mode="r")
            self._whole = np.load(self.emb_dir / "embeddings_whole.fp16.npy", mmap_mode="r")
            self._aug = np.load(self.emb_dir / "embeddings_aug.fp16.npy", mmap_mode="r")

    def _sample_leave_one_out_embedding(
        self,
        spk_id: str,
        exclude_utt_ids: list[str],
        rng: np.random.Generator,
        *,
        for_teacher: bool = False,
    ) -> np.ndarray:
        assert self._w500 is not None and self._whole is not None and self._aug is not None
        if not spk_id or spk_id not in self.spk_slices:
            return np.zeros(256, dtype=np.float32)

        s, e = self.spk_slices[spk_id]
        n = e - s
        utt_pos = self.spk_utt_pos[spk_id]
        excl_local = {utt_pos[uid] for uid in exclude_utt_ids if uid in utt_pos}
        avail = [i for i in range(n) if i not in excl_local] or list(range(n))

        if for_teacher:
            chosen_local = np.array(avail, dtype=np.int64)
            vecs = np.asarray(self._w500[s + chosen_local], dtype=np.float32)
            mean_v = vecs.sum(axis=0, dtype=np.float64)
            return (mean_v / max(float(np.linalg.norm(mean_v)), 1e-8)).astype(np.float32)

        k_choices = (1, 2, 3, 5)
        k = min(int(k_choices[int(rng.integers(0, len(k_choices)))]), len(avail))
        chosen_local = rng.choice(avail, size=k, replace=False) if len(avail) > k else np.array(avail, dtype=np.int64)
        global_idx = s + chosen_local

        roll = float(rng.random())
        if roll < 0.55:
            vecs = np.asarray(self._w500[global_idx], dtype=np.float32)
        elif roll < 0.80:
            vecs = np.asarray(self._aug[global_idx], dtype=np.float32)
        else:
            vecs = np.asarray(self._whole[global_idx], dtype=np.float32)

        mean_v = vecs.sum(axis=0, dtype=np.float64)
        emb = (mean_v / max(float(np.linalg.norm(mean_v)), 1e-8)).astype(np.float32)
        if rng.random() < 0.35:
            sigma = float(rng.uniform(0.015, 0.045))
            emb = emb + rng.normal(0.0, sigma, size=256).astype(np.float32)
            emb = (emb / max(float(np.linalg.norm(emb)), 1e-8)).astype(np.float32)
        return emb

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self._ensure_worker_state()
        assert self._pools is not None
        seed_i = self.base_seed + self.epoch * 1_000_003 + idx * 7919
        if self.dual_tap:
            wav5, row = synthesize_example_dual(
                self._pools,
                seed_i,
                is_train=True,
                allow_fallback_dropout=True,
                causal_hw_prob=self.causal_hw_prob,
                aec_frontend=self.aec_frontend,
            )
            mic = np.ascontiguousarray(wav5[:, 0], dtype=np.float32)
            ren = np.ascontiguousarray(wav5[:, 1], dtype=np.float32)
            mic_after = np.ascontiguousarray(wav5[:, 2], dtype=np.float32)
            has_aec = float(row.get("has_after_aec", 1.0))
            prop_near = np.ascontiguousarray(np.clip(np.nan_to_num(lfilter(_HPF_B, _HPF_A, wav5[:, 3]), nan=0.0), -0.98, 0.98), dtype=np.float32)
        else:
            wav4, row = synthesize_example(self._pools, seed_i)
            mic = np.ascontiguousarray(wav4[:, 0], dtype=np.float32)
            ren = np.ascontiguousarray(wav4[:, 1], dtype=np.float32)
            mic_after = np.zeros(SEQUENCE_SAMPLES, dtype=np.float32)
            has_aec = 0.0
            prop_near = np.ascontiguousarray(np.clip(np.nan_to_num(lfilter(_HPF_B, _HPF_A, wav4[:, 2]), nan=0.0), -0.98, 0.98), dtype=np.float32)
        has_spk = float(row["has_speaker"])
        rng = np.random.default_rng(seed_i ^ 0x5A17)

        excl_ids = list(row.get("target_utterance_ids", [])) + list(row.get("render_utterance_ids", []))
        target_spk = str(row.get("target_speaker_id", ""))
        impostor_spk = str(row.get("impostor_speaker_id", ""))

        if has_spk > 0.5 and target_spk:
            spk_emb = self._sample_leave_one_out_embedding(target_spk, excl_ids, rng, for_teacher=False)
            teacher_target = self._sample_leave_one_out_embedding(target_spk, excl_ids, rng, for_teacher=True)
        else:
            spk_emb = np.zeros(256, dtype=np.float32)
            teacher_target = np.zeros(256, dtype=np.float32)

        if has_spk > 0.5 and impostor_spk:
            teacher_impostor = self._sample_leave_one_out_embedding(impostor_spk, [], rng, for_teacher=True)
        else:
            teacher_impostor = np.zeros(256, dtype=np.float32)

        target_cls = self.train_cls_map.get(target_spk, -1)
        impostor_cls = self.train_cls_map.get(impostor_spk, -1)

        y_near = decode_rle(row["y_near_rle"], NUM_FRAMES)
        y_target = decode_rle(row["y_target_rle"], NUM_FRAMES)
        overlap = decode_rle(row["overlap_rle"], NUM_FRAMES)
        ambig_overlap = decode_rle(row["ambiguous_overlap_rle"], NUM_FRAMES)

        short_onset_mask = np.zeros(NUM_FRAMES, dtype=np.float32)
        for onset_f in row.get("short_onset_frames", []):
            f0 = max(0, min(NUM_FRAMES - 1, int(onset_f)))
            short_onset_mask[f0] = 1.0

        return {
            "microphone": torch.from_numpy(mic),
            "render": torch.from_numpy(ren),
            "microphone_after_aec": torch.from_numpy(mic_after),
            "has_after_aec": torch.tensor([has_aec], dtype=torch.float32),
            "prop_nearend": torch.from_numpy(prop_near),
            "speaker_embedding": torch.from_numpy(spk_emb),
            "teacher_target_emb": torch.from_numpy(teacher_target),
            "teacher_impostor_emb": torch.from_numpy(teacher_impostor),
            "target_train_cls": torch.tensor(target_cls, dtype=torch.long),
            "impostor_train_cls": torch.tensor(impostor_cls, dtype=torch.long),
            "has_speaker": torch.tensor([has_spk], dtype=torch.float32),
            "y_near": torch.from_numpy(y_near),
            "y_target": torch.from_numpy(y_target),
            "overlap_mask": torch.from_numpy(overlap),
            "ambiguous_overlap_mask": torch.from_numpy(ambig_overlap),
            "short_onset_mask": torch.from_numpy(short_onset_mask),
            "scenario_id": torch.tensor(SCENARIO_TO_ID[row["scenario"]], dtype=torch.long),
            "has_short": torch.tensor(1.0 if row.get("has_short_utterance") else 0.0, dtype=torch.float32),
            "ser_db": torch.tensor(float(row.get("ser_db", 0.0)), dtype=torch.float32),
        }
