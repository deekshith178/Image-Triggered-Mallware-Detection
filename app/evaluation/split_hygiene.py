"""
Split hygiene: pixel-level duplicate, near-duplicate and cover/stego pair checks.

`integrity.py` compares cover IDs and *file-byte* SHA-256 on a sample. That misses
re-encoded copies (same pixels, different bytes), visually near-identical covers placed in
different splits, and stego files that are not a bit-0 modification of their listed cover.
This module checks all three on decoded pixels, for every manifest row:

1. Exact duplicates: SHA-256 of the RGB pixel array (Pillow ``convert('RGB')``, alpha
   dropped, the same decode the detectors use) plus its shape. Any hash shared by two split
   groups (train / val / test) is leakage.
2. Near duplicates (clean covers only; every stego image derives from one): a 64-bit DCT
   perceptual hash. Cross-group pairs within ``PHASH_CANDIDATE_MAX_DISTANCE`` bits are
   candidates; a candidate is *confirmed* when the PSNR between the two RGB arrays is at
   least ``NEAR_DUPLICATE_MIN_PSNR_DB``. Both constants were fixed before the first run.
3. Pairs: each stego image is compared with the clean cover of the same ``cover_id`` in the
   same split group. A valid pair has the same shape, differs in bit 0 only, and differs
   somewhere (an unchanged "stego" image is a labelling problem).

It also records file-level properties (format, mode, size, metadata keys, bytes) per class,
because those are known class confounders in this dataset and must stay out of the models.

Pass rule (fixed before the first run): every row readable, labels consistent with their
folder, no cross-group exact duplicate, no confirmed cross-group near duplicate, and every
stego row a valid pair. Candidates below the PSNR bar are reported, not failed.

No payload content is decoded or stored: only hashes, counts and positions.
"""

from __future__ import annotations

import hashlib
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn

from app.robustness.payload import load_rgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASH_CANDIDATE_MAX_DISTANCE = 6
NEAR_DUPLICATE_MIN_PSNR_DB = 30.0
HISTOGRAM_MAX_DISTANCE = 10

PAIR_OK = "ok"
PAIR_STATUSES = (PAIR_OK, "identical_to_cover", "changes_above_lsb", "shape_mismatch",
                 "cover_missing", "unreadable")

# Manifest name -> split group. test_b64 / test_zip re-embed the test covers.
DEFAULT_MANIFESTS: Dict[str, str] = {
    "train": "train",
    "val": "val",
    "test": "test",
    "test_b64": "test",
    "test_zip": "test",
}

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pixel_sha256(rgb: np.ndarray) -> str:
    """SHA-256 of an RGB array including its shape, so re-encoded copies still match."""
    h = hashlib.sha256(f"{rgb.shape[0]}x{rgb.shape[1]}x{rgb.shape[2]}:".encode())
    h.update(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
    return h.hexdigest()


def perceptual_hash(rgb: np.ndarray) -> int:
    """64-bit DCT hash: 32x32 grey, 8x8 lowest frequencies, bit = coefficient > median (DC excluded)."""
    grey = Image.fromarray(rgb).convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(grey, dtype=np.float64), type=2, norm="ortho")[:8, :8].reshape(-1)
    median = np.median(low[1:])
    value = 0
    for bit in low > median:
        value = (value << 1) | int(bit)
    return value


def hamming_to_many(value: int, others: np.ndarray) -> np.ndarray:
    """Bit distance between one 64-bit hash and an array of them (uint64)."""
    xor = np.bitwise_xor(others, np.uint64(value))
    return _POPCOUNT[xor.view(np.uint8)].reshape(-1, 8).sum(axis=1)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """PSNR in dB between two uint8 arrays; ``b`` is resized to ``a`` when shapes differ."""
    if a.shape != b.shape:
        b = np.asarray(Image.fromarray(b).resize((a.shape[1], a.shape[0]), Image.Resampling.BILINEAR))
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)


def compare_pair(cover: np.ndarray, stego: np.ndarray) -> Dict:
    """Classify a cover/stego pair by where the two pixel arrays differ."""
    if cover.shape != stego.shape:
        return {"pair_status": "shape_mismatch", "lsb_changed": None, "high_changed": None,
                "last_changed_sample": None}
    diff = np.bitwise_xor(cover, stego).reshape(-1)
    high = int(np.count_nonzero(diff >> 1))
    lsb = int(np.count_nonzero(diff & 1))
    changed = np.flatnonzero(diff)
    last = int(changed[-1]) if changed.size else None
    if high:
        status = "changes_above_lsb"
    elif lsb == 0:
        status = "identical_to_cover"
    else:
        status = PAIR_OK
    return {"pair_status": status, "lsb_changed": lsb, "high_changed": high,
            "last_changed_sample": last}


def _file_facts(path: Path) -> Dict:
    with Image.open(path) as img:
        return {
            "format": img.format or path.suffix.lstrip(".").upper(),
            "mode": img.mode,
            "width": img.size[0],
            "height": img.size[1],
            "info_keys": ";".join(sorted(str(k) for k in img.info)),
        }


@dataclass(frozen=True)
class _Row:
    rel_path: str
    group: str
    manifests: str
    label: int
    family: str
    variant: str
    cover_id: str


def _resolve(root: Path, rel_path: str) -> Path:
    return Path(rel_path) if os.path.isabs(rel_path) else root / rel_path


def _audit_cover_group(args: Tuple[str, List[_Row]]) -> List[Dict]:
    """Worker: one split group's clean cover plus every stego image listed for it."""
    root_str, rows = args
    root = Path(root_str)
    out: List[Dict] = []
    cover_rgb: Optional[np.ndarray] = None
    cover_rows = [r for r in rows if r.label == 0]
    stego_rows = [r for r in rows if r.label != 0]
    for row in cover_rows + stego_rows:
        rec = {"rel_path": row.rel_path, "group": row.group, "manifests": row.manifests,
               "label": row.label, "family": row.family, "variant": row.variant,
               "cover_id": row.cover_id, "readable": False, "error": "",
               "label_matches_folder": _label_matches_folder(row)}
        path = _resolve(root, row.rel_path)
        try:
            rec["file_bytes"] = path.stat().st_size
            rec.update(_file_facts(path))
            rgb = load_rgb(path)
            rec["readable"] = True
        except Exception as exc:  # recorded; the run continues
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rgb = None
        if rgb is not None:
            rec["pixel_sha256"] = pixel_sha256(rgb)
        if row.label == 0:
            if rgb is not None:
                rec["phash"] = f"{perceptual_hash(rgb):016x}"
                if cover_rgb is None:
                    cover_rgb = rgb
        else:
            if rgb is None:
                rec.update(pair_status="unreadable")
            elif cover_rgb is None:
                rec.update(pair_status="cover_missing")
            else:
                rec.update(compare_pair(cover_rgb, rgb))
        out.append(rec)
    return out


def _label_matches_folder(row: _Row) -> bool:
    parts = Path(row.rel_path).parts
    is_clean_folder = "clean" in parts
    return is_clean_folder == (row.label == 0)


def load_rows(manifest_dir: Path, manifests: Dict[str, str]) -> List[_Row]:
    """Read the manifests and merge rows that list the same file (shared test covers)."""
    merged: Dict[str, Dict] = {}
    for name, group in manifests.items():
        path = Path(manifest_dir) / f"manifest_{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"manifest missing: {path}")
        df = pd.read_csv(path, dtype={"cover_id": str})
        for rec in df.to_dict("records"):
            key = rec["rel_path"]
            if key in merged:
                if merged[key]["group"] != group:
                    raise ValueError(f"{key} is listed in two split groups")
                merged[key]["manifests"].append(name)
                continue
            merged[key] = {"rel_path": key, "group": group, "manifests": [name],
                           "label": int(rec["label"]), "family": str(rec.get("algorithm", "")),
                           "variant": str(rec.get("variant", "")), "cover_id": str(rec["cover_id"])}
    return [_Row(manifests=";".join(m.pop("manifests")), **m) for m in merged.values()]


def scan(rows: Sequence[_Row], root: Path = PROJECT_ROOT, workers: int = 1,
         chunk: int = 32) -> List[Dict]:
    """Decode every row once and return one record per image."""
    groups: Dict[Tuple[str, str], List[_Row]] = defaultdict(list)
    for row in rows:
        groups[(row.group, row.cover_id)].append(row)
    tasks = [(str(root), groups[k]) for k in sorted(groups)]
    records: List[Dict] = []
    if workers <= 1:
        for task in tasks:
            records.extend(_audit_cover_group(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_audit_cover_group, tasks, chunksize=chunk):
                records.extend(part)
    return records


def find_exact_duplicates(records: Iterable[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """Pixel-hash collisions: (cross-group, within-group) lists of {pixel_sha256, paths}."""
    by_hash: Dict[str, List[Dict]] = defaultdict(list)
    for rec in records:
        if rec.get("pixel_sha256"):
            by_hash[rec["pixel_sha256"]].append(rec)
    cross, within = [], []
    for h, recs in by_hash.items():
        if len(recs) < 2:
            continue
        entry = {"pixel_sha256": h, "groups": sorted({r["group"] for r in recs}),
                 "paths": sorted(r["rel_path"] for r in recs),
                 "labels": sorted({r["label"] for r in recs})}
        (cross if len(entry["groups"]) > 1 else within).append(entry)
    return cross, within


def find_near_duplicates(records: Sequence[Dict], root: Path = PROJECT_ROOT,
                         max_distance: int = PHASH_CANDIDATE_MAX_DISTANCE,
                         min_psnr_db: float = NEAR_DUPLICATE_MIN_PSNR_DB,
                         histogram_max: int = HISTOGRAM_MAX_DISTANCE) -> Dict:
    """Cross-group perceptual-hash pairs among clean covers, confirmed by PSNR."""
    covers = [r for r in records if r["label"] == 0 and r.get("phash")]
    groups = sorted({r["group"] for r in covers})
    hashes = {g: np.array([int(r["phash"], 16) for r in covers if r["group"] == g], dtype=np.uint64)
              for g in groups}
    members = {g: [r for r in covers if r["group"] == g] for g in groups}
    histogram = Counter()
    candidates: List[Dict] = []
    for i, ga in enumerate(groups):
        for gb in groups[i + 1:]:
            for ra, ha in zip(members[ga], hashes[ga].tolist()):
                dist = hamming_to_many(int(ha), hashes[gb])
                for d in dist[dist <= histogram_max].tolist():
                    histogram[int(d)] += 1
                for j in np.flatnonzero(dist <= max_distance).tolist():
                    rb = members[gb][j]
                    candidates.append({"path_a": ra["rel_path"], "group_a": ga,
                                       "path_b": rb["rel_path"], "group_b": gb,
                                       "phash_distance": int(dist[j])})
    cache: Dict[str, np.ndarray] = {}

    def pixels(rel_path: str) -> np.ndarray:
        if rel_path not in cache:
            if len(cache) >= 256:
                cache.pop(next(iter(cache)))
            cache[rel_path] = load_rgb(_resolve(root, rel_path))
        return cache[rel_path]

    for cand in candidates:
        a = pixels(cand["path_a"])
        b = pixels(cand["path_b"])
        value = psnr(a, b)
        cand["psnr_db"] = None if np.isinf(value) else round(value, 2)
        cand["confirmed"] = bool(value >= min_psnr_db)
    pairs_compared = sum(len(members[ga]) * len(members[gb])
                         for i, ga in enumerate(groups) for gb in groups[i + 1:])
    return {"groups": groups, "covers_per_group": {g: len(members[g]) for g in groups},
            "pairs_compared": pairs_compared,
            "distance_histogram": {str(d): histogram.get(d, 0) for d in range(histogram_max + 1)},
            "candidate_max_distance": max_distance, "min_psnr_db": min_psnr_db,
            "candidates": sorted(candidates, key=lambda c: (c["phash_distance"], c["path_a"])),
            "confirmed": sum(c["confirmed"] for c in candidates)}


def composition(records: Iterable[Dict]) -> Dict:
    """File-level properties per (group, label): the known class confounders."""
    table: Dict[str, Dict] = {}
    by_key: Dict[str, List[Dict]] = defaultdict(list)
    for rec in records:
        if rec["readable"]:
            by_key[f"{rec['group']}/{'clean' if rec['label'] == 0 else 'stego'}"].append(rec)
    for key in sorted(by_key):
        recs = by_key[key]
        sizes = np.array([r["file_bytes"] for r in recs], dtype=np.float64)
        table[key] = {
            "n": len(recs),
            "format": dict(Counter(r["format"] for r in recs)),
            "mode": dict(Counter(r["mode"] for r in recs)),
            "dimensions": dict(Counter(f"{r['width']}x{r['height']}" for r in recs)),
            "info_keys": dict(Counter(r["info_keys"] or "(none)" for r in recs)),
            "file_bytes": {"min": int(sizes.min()), "median": float(np.median(sizes)),
                           "max": int(sizes.max())},
        }
    return table


def summarize(records: Sequence[Dict], near: Dict) -> Dict:
    """Counts, findings and the pre-registered pass/fail verdict."""
    cross, within = find_exact_duplicates(records)
    unreadable = [r["rel_path"] for r in records if not r["readable"]]
    label_mismatch = [r["rel_path"] for r in records if not r["label_matches_folder"]]
    stego = [r for r in records if r["label"] != 0]
    pair_counts = Counter(r.get("pair_status") for r in stego)
    bad_pairs = [{"rel_path": r["rel_path"], "pair_status": r.get("pair_status"),
                  "high_changed": r.get("high_changed")}
                 for r in stego if r.get("pair_status") != PAIR_OK]
    lsb = np.array([r["lsb_changed"] for r in stego if r.get("pair_status") == PAIR_OK], dtype=np.float64)
    checks = {
        "all_rows_readable": not unreadable,
        "labels_match_folders": not label_mismatch,
        "no_cross_group_exact_duplicates": not cross,
        "no_confirmed_cross_group_near_duplicates": near["confirmed"] == 0,
        "all_stego_rows_valid_pairs": not bad_pairs,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "rows": {"images": len(records),
                 "by_group_label": dict(Counter(f"{r['group']}/{'clean' if r['label'] == 0 else 'stego'}"
                                                for r in records))},
        "unreadable": unreadable,
        "label_mismatch": label_mismatch,
        "exact_duplicates": {"cross_group": cross, "within_group_count": len(within),
                             "within_group": within[:50]},
        "near_duplicates": {k: v for k, v in near.items() if k != "candidates"},
        "pairs": {"status_counts": {s: pair_counts.get(s, 0) for s in PAIR_STATUSES},
                  "invalid": bad_pairs[:200], "invalid_count": len(bad_pairs),
                  "lsb_changed": ({"min": int(lsb.min()), "median": float(np.median(lsb)),
                                   "max": int(lsb.max())} if lsb.size else None)},
        "composition": composition(records),
    }
