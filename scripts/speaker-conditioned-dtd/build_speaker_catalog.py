from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DEFAULT_V5_MANIFESTS = Path(r"E:\Projects\render-aware-dtd\datasets\render-aware-dtd-v5\manifests")
DEFAULT_CNCELEB_ROOT = Path(r"E:\Projects\render-aware-dtd\datasets\cn-celeb2_v2")
DEFAULT_RAMC_ROOT = Path(r"E:\Projects\render-aware-dtd\datasets\MagicData-RAMC\MDT2021S003")
DEFAULT_KWS_ROOT = Path(r"E:\Projects\kws-train\datasets")

FORBIDDEN_PATH_TOKENS = (
    "mobvoi_hotword_dataset",
    "aishell-wakeup",
    "hotwords_testsets",
    "xiaoyun_pos_testsets",
    "assistant_acceptance_audio",
    "voicebox-assistant-evaluation",
)

CNCELEB_EXCLUDED_GENRES = ("singing", "advertisement")
CNCELEB_PREFERRED_ENROLL_GENRES = ("interview", "speech", "recitation", "vlog", "live_broadcast")

RAMC_LINE_RE = re.compile(r"^\[([0-9.]+),([0-9.]+)\]\t([^\t]+)\t([^\t]+)\t(.*)$")


def stable_hash_float(key: str) -> float:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def assert_not_forbidden(path_str: str) -> None:
    lower = path_str.lower()
    for token in FORBIDDEN_PATH_TOKENS:
        if token in lower:
            raise AssertionError(f"Forbidden KWS/acceptance asset leaked into catalog: {path_str}")


def parse_gender(raw: str) -> str:
    s = raw.strip().lower()
    if s in ("m", "male", "男") or s.startswith("男"):
        return "M"
    if s in ("f", "female", "女") or s.startswith("女"):
        return "F"
    return "U"


def discover_cnceleb1(root: Path, speakers: dict[str, dict[str, Any]]) -> dict[str, int]:
    cn1 = root.resolve() / "cn-celeb_v2" / "CN-Celeb_flac"
    dev_lst = cn1 / "dev" / "dev.lst"
    dev_ids = {line.strip() for line in dev_lst.read_text(encoding="utf-8").splitlines() if line.strip()}
    data_dir = cn1 / "data"

    stats = Counter()
    for spk_entry in sorted(os.scandir(data_dir), key=lambda e: e.name):
        if not spk_entry.is_dir():
            continue
        raw_id = spk_entry.name
        if raw_id in dev_ids:
            split = "train"
        else:
            split = "validation" if stable_hash_float(f"cnceleb1_eval:{raw_id}") < 0.5 else "test"

        utts = []
        for entry in sorted(os.scandir(spk_entry.path), key=lambda e: e.name):
            name = entry.name
            if not name.lower().endswith(".flac"):
                continue
            stem = name[:-5]
            genre = stem.split("-", 1)[0].lower()
            if genre in CNCELEB_EXCLUDED_GENRES:
                stats["excluded_genre"] += 1
                continue
            p_str = entry.path
            assert_not_forbidden(p_str)
            utts.append(
                {
                    "utt_id": f"cnceleb1:{raw_id}:{stem}",
                    "path": p_str,
                    "start_s": 0.0,
                    "end_s": -1.0,
                    "genre": genre,
                    "prefer_enroll": genre in CNCELEB_PREFERRED_ENROLL_GENRES,
                    "text": "",
                }
            )
        if len(utts) < 5:
            stats["dropped_low_count_spk"] += 1
            continue
        spk_key = f"cnceleb1:{raw_id}"
        speakers[spk_key] = {
            "speaker_id": spk_key,
            "corpus": "cnceleb1",
            "split": split,
            "gender": "U",
            "sessions": [],
            "partners": [],
            "utterances": utts,
            "short_utterances": [],
        }
        stats[f"spk_{split}"] += 1
        stats[f"utt_{split}"] += len(utts)
    return dict(stats)


def discover_cnceleb2(root: Path, speakers: dict[str, dict[str, Any]]) -> dict[str, int]:
    cn2_data = root.resolve() / "CN-Celeb2_flac" / "data"
    stats = Counter()
    for spk_entry in sorted(os.scandir(cn2_data), key=lambda e: e.name):
        if not spk_entry.is_dir():
            continue
        raw_id = spk_entry.name
        utts = []
        for entry in sorted(os.scandir(spk_entry.path), key=lambda e: e.name):
            name = entry.name
            if not name.lower().endswith(".flac"):
                continue
            stem = name[:-5]
            genre = stem.split("-", 1)[0].lower()
            if genre in CNCELEB_EXCLUDED_GENRES:
                stats["excluded_genre"] += 1
                continue
            p_str = entry.path
            assert_not_forbidden(p_str)
            utts.append(
                {
                    "utt_id": f"cnceleb2:{raw_id}:{stem}",
                    "path": p_str,
                    "start_s": 0.0,
                    "end_s": -1.0,
                    "genre": genre,
                    "prefer_enroll": genre in CNCELEB_PREFERRED_ENROLL_GENRES,
                    "text": "",
                }
            )
        if len(utts) < 5:
            stats["dropped_low_count_spk"] += 1
            continue
        spk_key = f"cnceleb2:{raw_id}"
        speakers[spk_key] = {
            "speaker_id": spk_key,
            "corpus": "cnceleb2",
            "split": "train",
            "gender": "U",
            "sessions": [],
            "partners": [],
            "utterances": utts,
            "short_utterances": [],
        }
        stats["spk_train"] += 1
        stats["utt_train"] += len(utts)
    return dict(stats)


def discover_magicdata_ramc(
    ramc_root: Path,
    speakers: dict[str, dict[str, Any]],
    *,
    partner_safety_margin_s: float = 0.0,
) -> dict[str, Any]:
    spk_gender: dict[str, str] = {}
    spkinfo = ramc_root / "SPKINFO.txt"
    if spkinfo.is_file():
        for line in spkinfo.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 3:
                spk_gender[parts[1].strip()] = parse_gender(parts[2])

    txt_dir = ramc_root / "TXT"
    wav_dir = ramc_root / "WAV"

    # Parse all sessions first to build speaker-session connected components -> 0 speaker AND 0 session overlap!
    session_records: list[tuple[str, str, list[tuple[float, float, str, str, str]]]] = []
    adj: dict[str, set[str]] = defaultdict(set)
    spk_sessions: dict[str, set[str]] = defaultdict(set)
    stats = Counter()

    for txt_path in sorted(txt_dir.glob("*.txt")):
        sess_id = txt_path.stem
        wav_path = wav_dir / f"{sess_id}.wav"
        if not wav_path.is_file():
            stats["missing_wav"] += 1
            continue
        wav_str = str(wav_path.resolve())
        assert_not_forbidden(wav_str)
        turns: list[tuple[float, float, str, str, str]] = []
        sess_spks: set[str] = set()
        for line in txt_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = RAMC_LINE_RE.match(line.strip())
            if not m:
                continue
            s_t = float(m.group(1))
            e_t = float(m.group(2))
            spk = m.group(3).strip()
            meta = m.group(4).strip()
            text = m.group(5).strip()
            if e_t <= s_t or not spk.startswith("G"):
                continue
            turns.append((s_t, e_t, spk, meta, text))
            # G00000000 is the dummy non-speech/unintelligible marker [*] across 348 sessions:
            # keep it in `turns` for overlap rejection, NEVER treat it as a real speaker!
            if spk == "G00000000":
                continue
            if spk not in spk_gender:
                spk_gender[spk] = parse_gender(meta.split(",", 1)[0])
            sess_spks.add(spk)
            spk_sessions[spk].add(sess_id)
        if not turns:
            continue
        for a in sess_spks:
            for b in sess_spks:
                if a != b:
                    adj[a].add(b)
        turns.sort(key=lambda item: (item[0], item[1]))
        session_records.append((sess_id, wav_str, turns))

    # Connected components of speakers across shared sessions
    all_ramc_spks = sorted(spk_sessions.keys())
    visited: set[str] = set()
    components: list[list[str]] = []
    for spk in all_ramc_spks:
        if spk in visited:
            continue
        comp = []
        stack = [spk]
        visited.add(spk)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in sorted(adj.get(cur, ())):
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        components.append(sorted(comp))

    # Deterministic component-level split targeting ~540 train (~81.3%), ~40 val (~6.0%), ~84 test (~12.7%)
    # Guarantees ZERO speaker overlap AND ZERO session overlap across splits!
    spk_split: dict[str, str] = {}
    for comp in components:
        h = stable_hash_float(f"ramc_comp:{comp[0]}")
        if h < 0.062:
            sp = "validation"
        elif h < 0.188:
            sp = "test"
        else:
            sp = "train"
        for spk in comp:
            spk_split[spk] = sp

    per_spk_utts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_spk_shorts: dict[str, list[dict[str, Any]]] = defaultdict(list)
    short_word_hist: Counter[str] = Counter()

    for sess_id, wav_str, turns in session_records:
        # Check non-overlap + partner safety margin against every turn from OTHER speakers
        n_turns = len(turns)
        for i, (s_t, e_t, spk, _meta, text) in enumerate(turns):
            if spk == "G00000000":
                continue
            dur = e_t - s_t
            if "[+]" in text or "[*]" in text or text in ("", "[ENS]", "[SONANT]", "[MUSIC]", "[LAUGHTER]"):
                stats["skipped_marker"] += 1
                continue

            # Check overlap with any turn (especially other speaker) within safety margin
            overlaps_other = False
            overlaps_any = False
            for j in range(max(0, i - 10), min(n_turns, i + 11)):
                if j == i:
                    continue
                os_t, oe_t, ospk, _, _ = turns[j]
                if os_t < e_t and oe_t > s_t:
                    overlaps_any = True
                if ospk != spk and (os_t < e_t + partner_safety_margin_s and oe_t > s_t - partner_safety_margin_s):
                    overlaps_other = True
                    break
            if overlaps_any or overlaps_other:
                stats["skipped_overlap_or_margin"] += 1
                continue

            clean_text = re.sub(r"[\s，。？！、,.?!]+", "", text)
            rec = {
                "utt_id": f"ramc:{sess_id}:{i:04d}",
                "path": wav_str,
                "start_s": round(s_t, 3),
                "end_s": round(e_t, 3),
                "duration_s": round(dur, 3),
                "session_id": sess_id,
                "genre": "dialog",
                "prefer_enroll": 2.0 <= dur <= 7.0,
                "text": clean_text,
            }
            if 0.15 <= dur <= 0.60 and clean_text:
                per_spk_shorts[spk].append(rec)
                short_word_hist[clean_text] += 1
                stats["short_utts"] += 1
            elif 0.80 <= dur <= 8.0:
                per_spk_utts[spk].append(rec)
                stats["normal_utts"] += 1

    for spk in all_ramc_spks:
        utts = per_spk_utts.get(spk, [])
        if len(utts) < 5:
            stats["dropped_low_count_spk"] += 1
            continue
        sp = spk_split[spk]
        spk_key = f"ramc:{spk}"
        partners = sorted(f"ramc:{nb}" for nb in adj.get(spk, ()) if len(per_spk_utts.get(nb, [])) >= 5)
        speakers[spk_key] = {
            "speaker_id": spk_key,
            "corpus": "magicdata_ramc",
            "split": sp,
            "gender": spk_gender.get(spk, "U"),
            "sessions": sorted(spk_sessions[spk]),
            "partners": partners,
            "utterances": utts,
            "short_utterances": per_spk_shorts.get(spk, []),
        }
        stats[f"spk_{sp}"] += 1
        stats[f"utt_{sp}"] += len(utts)
        stats[f"short_{sp}"] += len(per_spk_shorts.get(spk, []))

    return {
        "counts": dict(stats),
        "components": len(components),
        "top_20_short_words": short_word_hist.most_common(20),
    }


def discover_aishell1(kws_root: Path, speakers: dict[str, dict[str, Any]]) -> dict[str, int]:
    base = kws_root.resolve() / "speech_asr_aishell1_trainsets"
    mapping = [
        ("train", base / "speech_asr_aishell_trainsets" / "wav" / "train"),
        ("validation", base / "speech_asr_aishell_devsets" / "wav" / "dev"),
        ("test", base / "speech_asr_aishell_testsets" / "wav" / "test"),
    ]
    stats = Counter()
    seen_spks: dict[str, str] = {}
    for split, split_dir in mapping:
        for spk_entry in sorted(os.scandir(split_dir), key=lambda e: e.name):
            if not spk_entry.is_dir():
                continue
            raw_id = spk_entry.name
            if raw_id in seen_spks:
                raise AssertionError(f"AISHELL-1 cross-split speaker overlap: {raw_id}")
            seen_spks[raw_id] = split
            utts = []
            for entry in sorted(os.scandir(spk_entry.path), key=lambda e: e.name):
                if not entry.name.lower().endswith(".wav"):
                    continue
                p_str = entry.path
                assert_not_forbidden(p_str)
                utts.append(
                    {
                        "utt_id": f"aishell1:{raw_id}:{entry.name[:-4]}",
                        "path": p_str,
                        "start_s": 0.0,
                        "end_s": -1.0,
                        "genre": "read",
                        "prefer_enroll": True,
                        "text": "",
                    }
                )
            if len(utts) < 5:
                continue
            spk_key = f"aishell1:{raw_id}"
            speakers[spk_key] = {
                "speaker_id": spk_key,
                "corpus": "aishell1",
                "split": split,
                "gender": "U",
                "sessions": [],
                "partners": [],
                "utterances": utts,
                "short_utterances": [],
            }
            stats[f"spk_{split}"] += 1
            stats[f"utt_{split}"] += len(utts)
    return dict(stats)


def discover_aishell3(kws_root: Path, speakers: dict[str, dict[str, Any]]) -> dict[str, int]:
    base = kws_root.resolve() / "aishell3_16k"
    spk_gender: dict[str, str] = {}
    info_path = base / "spk-info.txt"
    if info_path.is_file():
        for line in info_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                spk_gender[parts[0].strip()] = parse_gender(parts[2])

    merged: dict[str, dict[str, str]] = defaultdict(dict)
    for sub in ("train/wav", "test/wav"):
        sub_dir = base / sub
        if not sub_dir.is_dir():
            continue
        for spk_entry in sorted(os.scandir(sub_dir), key=lambda e: e.name):
            if not spk_entry.is_dir():
                continue
            for entry in os.scandir(spk_entry.path):
                if entry.name.lower().endswith(".wav"):
                    merged[spk_entry.name][entry.name[:-4]] = entry.path

    stats = Counter()
    for raw_id, uniq in sorted(merged.items()):
        if len(uniq) < 5:
            stats["dropped_low_count_spk"] += 1
            continue
        h = stable_hash_float(f"aishell3:{raw_id}")
        if h < 0.07:
            split = "validation"
        elif h < 0.155:
            split = "test"
        else:
            split = "train"
        utts = []
        for stem, p_str in sorted(uniq.items()):
            assert_not_forbidden(p_str)
            utts.append(
                {
                    "utt_id": f"aishell3:{raw_id}:{stem}",
                    "path": p_str,
                    "start_s": 0.0,
                    "end_s": -1.0,
                    "genre": "read",
                    "prefer_enroll": True,
                    "text": "",
                }
            )
        spk_key = f"aishell3:{raw_id}"
        speakers[spk_key] = {
            "speaker_id": spk_key,
            "corpus": "aishell3",
            "split": split,
            "gender": spk_gender.get(raw_id, "U"),
            "sessions": [],
            "partners": [],
            "utterances": utts,
            "short_utterances": [],
        }
        stats[f"spk_{split}"] += 1
        stats[f"utt_{split}"] += len(utts)
    return dict(stats)


def discover_thchs30(kws_root: Path, speakers: dict[str, dict[str, Any]]) -> dict[str, int]:
    base = kws_root.resolve() / "THCHS30_2015" / "data_thchs30"
    by_spk_train: dict[str, list[tuple[str, str]]] = defaultdict(list)
    by_spk_test: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for sub in ("train", "dev"):
        for entry in sorted(os.scandir(base / sub), key=lambda e: e.name):
            if entry.name.lower().endswith(".wav"):
                stem = entry.name[:-4]
                by_spk_train[stem.split("_", 1)[0]].append((stem, entry.path))
    for entry in sorted(os.scandir(base / "test"), key=lambda e: e.name):
        if entry.name.lower().endswith(".wav"):
            stem = entry.name[:-4]
            by_spk_test[stem.split("_", 1)[0]].append((stem, entry.path))

    overlap = set(by_spk_train.keys()) & set(by_spk_test.keys())
    if overlap:
        raise AssertionError(f"THCHS30 unexpected train/test speaker overlap: {overlap}")

    stats = Counter()
    for split, mapping in (("train", by_spk_train), ("test", by_spk_test)):
        for raw_id, files in sorted(mapping.items()):
            if len(files) < 5:
                continue
            utts = []
            for stem, p_str in sorted(files):
                assert_not_forbidden(p_str)
                utts.append(
                    {
                        "utt_id": f"thchs30:{raw_id}:{stem}",
                        "path": p_str,
                        "start_s": 0.0,
                        "end_s": -1.0,
                        "genre": "read",
                        "prefer_enroll": True,
                        "text": "",
                    }
                )
            spk_key = f"thchs30:{raw_id}"
            speakers[spk_key] = {
                "speaker_id": spk_key,
                "corpus": "thchs30",
                "split": split,
                "gender": "U",
                "sessions": [],
                "partners": [],
                "utterances": utts,
                "short_utterances": [],
            }
            stats[f"spk_{split}"] += 1
            stats[f"utt_{split}"] += len(utts)
    return dict(stats)


def discover_but_from_v5(v5_manifests: Path, speakers: dict[str, dict[str, Any]], *, max_utts_per_spk: int = 120) -> dict[str, int]:
    """Read BUT LibriSpeech replayed directly from read-only v5 manifests (preserving room + speaker disjointness)."""
    stats = Counter()
    rooms_by_split: dict[str, set[str]] = defaultdict(set)
    for split in ("train", "validation", "test"):
        mpath = v5_manifests / f"but_replayed_{split}.jsonl"
        by_spk_utt: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        with mpath.open("r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                spk = str(row["speaker"])
                uid = str(row["utterance_id"])
                rooms_by_split[split].add(str(row["room"]))
                by_spk_utt[spk][uid].append(row)

        for raw_id, uid_map in sorted(by_spk_utt.items()):
            utts = []
            for uid in sorted(uid_map.keys())[:max_utts_per_spk]:
                # Pick deterministic primary view + up to 2 views per utterance to keep catalog compact
                rows = uid_map[uid]
                chosen = rows[0]
                p_str = str(chosen["path"])
                assert_not_forbidden(p_str)
                utts.append(
                    {
                        "utt_id": f"but:{raw_id}:{uid}",
                        "path": p_str,
                        "start_s": 0.0,
                        "end_s": -1.0,
                        "room": str(chosen["room"]),
                        "genre": "librispeech_reverb",
                        "prefer_enroll": True,
                        "text": "",
                    }
                )
            if len(utts) < 5:
                continue
            spk_key = f"but:{raw_id}"
            speakers[spk_key] = {
                "speaker_id": spk_key,
                "corpus": "but_replayed",
                "split": split,
                "gender": "U",
                "sessions": sorted(rooms_by_split[split]),
                "partners": [],
                "utterances": utts,
                "short_utterances": [],
            }
            stats[f"spk_{split}"] += 1
            stats[f"utt_{split}"] += len(utts)

    # Assert BUT rooms are disjoint across splits
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        inter = rooms_by_split[a] & rooms_by_split[b]
        if inter:
            raise AssertionError(f"BUT room overlap between {a} and {b}: {inter}")
    return dict(stats)


def verify_v5_aux_split_isolation(v5_manifests: Path) -> dict[str, Any]:
    """Audit read-only v5 auxiliary pools (AEC narrow/fullband/real, farend, noise, rir) for zero cross-split leak."""
    report: dict[str, Any] = {}
    for prefix, key_field in (
        ("narrow", "microphone"),
        ("fullband", "microphone"),
        ("real", "microphone"),
        ("farend", "path"),
        ("noise", "path"),
        ("rir", "path"),
    ):
        sets: dict[str, set[str]] = {}
        counts: dict[str, int] = {}
        for split in ("train", "validation", "test"):
            p = v5_manifests / f"{prefix}_{split}.jsonl"
            paths: set[str] = set()
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    val = str(row[key_field]).lower()
                    assert_not_forbidden(val)
                    paths.add(val)
            sets[split] = paths
            counts[split] = len(paths)
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            inter = sets[a] & sets[b]
            if inter:
                raise AssertionError(f"v5 {prefix} overlap between {a} and {b}: {len(inter)} files")
        report[prefix] = counts
    return report


def assert_zero_leakage(speakers: dict[str, dict[str, Any]]) -> dict[str, Any]:
    spks_by_split: dict[str, set[str]] = defaultdict(set)
    paths_by_split: dict[str, set[str]] = defaultdict(set)
    ramc_sessions_by_split: dict[str, set[str]] = defaultdict(set)
    but_rooms_by_split: dict[str, set[str]] = defaultdict(set)

    for spk_id, info in speakers.items():
        sp = info["split"]
        spks_by_split[sp].add(spk_id)
        for u in info["utterances"]:
            paths_by_split[sp].add(u["path"].lower())
            if info["corpus"] == "but_replayed" and u.get("room"):
                but_rooms_by_split[sp].add(u["room"])
        for u in info["short_utterances"]:
            paths_by_split[sp].add(u["path"].lower())
        if info["corpus"] == "magicdata_ramc":
            ramc_sessions_by_split[sp].update(info["sessions"])
            for partner in info["partners"]:
                if partner in speakers and speakers[partner]["split"] != sp:
                    raise AssertionError(f"MagicData partner split mismatch: {spk_id} ({sp}) vs {partner}")

    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if spks_by_split[a] & spks_by_split[b]:
            raise AssertionError(f"Speaker overlap between {a} and {b}")
        if paths_by_split[a] & paths_by_split[b]:
            raise AssertionError(f"Audio file path overlap between {a} and {b}")
        if ramc_sessions_by_split[a] & ramc_sessions_by_split[b]:
            raise AssertionError(f"MagicData session overlap between {a} and {b}")
        if but_rooms_by_split[a] & but_rooms_by_split[b]:
            raise AssertionError(f"BUT room overlap between {a} and {b}")

    return {
        "speakers_per_split": {k: len(v) for k, v in sorted(spks_by_split.items())},
        "ramc_sessions_per_split": {k: len(v) for k, v in sorted(ramc_sessions_by_split.items())},
        "but_rooms_per_split": {k: sorted(v) for k, v in sorted(but_rooms_by_split.items())},
        "zero_speaker_overlap": True,
        "zero_file_overlap": True,
        "zero_ramc_session_overlap": True,
        "zero_but_room_overlap": True,
    }


def make_poc_subset(
    speakers: dict[str, dict[str, Any]],
    *,
    train_per_corpus: dict[str, int] | None = None,
    val_per_corpus: dict[str, int] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build a balanced, zero-leakage M0 PoC speaker subset preserving MagicData conversation pairs."""
    if train_per_corpus is None:
        train_per_corpus = {
            "magicdata_ramc": 80,
            "cnceleb2": 70,
            "cnceleb1": 40,
            "aishell1": 40,
            "aishell3": 20,
            "thchs30": 10,
            "but_replayed": 6,
        }
    if val_per_corpus is None:
        val_per_corpus = {
            "magicdata_ramc": 24,
            "cnceleb1": 30,
            "aishell1": 16,
            "aishell3": 8,
            "but_replayed": 4,
        }

    subset: dict[str, dict[str, Any]] = {}
    for split, quotas in (("train", train_per_corpus), ("validation", val_per_corpus)):
        for corpus, limit in quotas.items():
            cands = sorted(k for k, v in speakers.items() if v["split"] == split and v["corpus"] == corpus)
            chosen: list[str] = []
            chosen_set: set[str] = set()
            for spk in cands:
                if len(chosen) >= limit:
                    break
                if spk in chosen_set:
                    continue
                chosen.append(spk)
                chosen_set.add(spk)
                # Pull MagicData same-session partner right along with this speaker so partner hard-negatives exist!
                if corpus == "magicdata_ramc":
                    for nb in speakers[spk]["partners"]:
                        if nb in speakers and speakers[nb]["split"] == split and nb not in chosen_set and len(chosen) < limit:
                            chosen.append(nb)
                            chosen_set.add(nb)
            for spk in chosen:
                entry = dict(speakers[spk])
                entry["partners"] = [p for p in entry["partners"] if p in chosen_set]
                subset[spk] = entry
    assert_zero_leakage(subset)
    return subset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build zero-leakage multi-corpus speaker catalog.")
    parser.add_argument("--out-dir", type=Path, default=Path(r"E:\Projects\render-aware-dtd\datasets\speaker-conditioned-dtd-v1\catalog"))
    parser.add_argument("--poc-out-dir", type=Path, default=None, help="Optional output dir for M0 PoC subset catalog")
    parser.add_argument("--v5-manifests", type=Path, default=DEFAULT_V5_MANIFESTS)
    parser.add_argument("--cnceleb-root", type=Path, default=DEFAULT_CNCELEB_ROOT)
    parser.add_argument("--ramc-root", type=Path, default=DEFAULT_RAMC_ROOT)
    parser.add_argument("--kws-root", type=Path, default=DEFAULT_KWS_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    speakers: dict[str, dict[str, Any]] = {}
    corpus_stats: dict[str, Any] = {}
    corpus_stats["cnceleb1"] = discover_cnceleb1(args.cnceleb_root, speakers)
    corpus_stats["cnceleb2"] = discover_cnceleb2(args.cnceleb_root, speakers)
    corpus_stats["magicdata_ramc"] = discover_magicdata_ramc(args.ramc_root, speakers)
    corpus_stats["aishell1"] = discover_aishell1(args.kws_root, speakers)
    corpus_stats["aishell3"] = discover_aishell3(args.kws_root, speakers)
    corpus_stats["thchs30"] = discover_thchs30(args.kws_root, speakers)
    corpus_stats["but_replayed"] = discover_but_from_v5(args.v5_manifests, speakers)

    leakage_audit = assert_zero_leakage(speakers)
    v5_aux_audit = verify_v5_aux_split_isolation(args.v5_manifests)

    per_split_corpus: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    short_per_split: Counter[str] = Counter()
    for info in speakers.values():
        per_split_corpus[info["split"]][info["corpus"]] += 1
        short_per_split[info["split"]] += len(info["short_utterances"])

    summary = {
        "total_speakers": len(speakers),
        "speakers_by_split_and_corpus": {k: dict(sorted(v.items())) for k, v in sorted(per_split_corpus.items())},
        "short_utterances_per_split": dict(sorted(short_per_split.items())),
        "leakage_audit": leakage_audit,
        "v5_aux_isolation_audit": v5_aux_audit,
        "corpus_stats": corpus_stats,
    }

    (args.out_dir / "catalog_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out_dir / "speaker_catalog.json").write_text(json.dumps({"speakers": speakers}, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"full_summary": {k: summary[k] for k in ("total_speakers", "speakers_by_split_and_corpus", "short_utterances_per_split", "leakage_audit")}}, ensure_ascii=False, indent=2))

    if args.poc_out_dir is not None:
        args.poc_out_dir.mkdir(parents=True, exist_ok=True)
        poc_spks = make_poc_subset(speakers)
        poc_audit = assert_zero_leakage(poc_spks)
        poc_by_sc: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        poc_shorts: Counter[str] = Counter()
        for info in poc_spks.values():
            poc_by_sc[info["split"]][info["corpus"]] += 1
            poc_shorts[info["split"]] += len(info["short_utterances"])
        poc_summary = {
            "total_speakers": len(poc_spks),
            "speakers_by_split_and_corpus": {k: dict(sorted(v.items())) for k, v in sorted(poc_by_sc.items())},
            "short_utterances_per_split": dict(sorted(poc_shorts.items())),
            "leakage_audit": poc_audit,
        }
        (args.poc_out_dir / "catalog_summary.json").write_text(json.dumps(poc_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        (args.poc_out_dir / "speaker_catalog.json").write_text(json.dumps({"speakers": poc_spks}, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"poc_summary": poc_summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
