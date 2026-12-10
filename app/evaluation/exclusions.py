"""
Split exclusions from the split-hygiene audit, and the evaluation subsets built from them.

The audit (tools/audit_split_hygiene.py, 2026-10-22) found two kinds of test images that
need separate reporting:

* ``leaked_test_covers``: test covers with a pixel-identical or confirmed near-duplicate
  cover in train or val. Every test image on such a cover (the clean cover and all its
  stego versions, in every test manifest) is not independent of training/validation.
* ``two_plane_stego``: stego images whose payload overflowed into bit 1. They stay
  positives, but they are outside the bit-0 LSB-replacement scope.

Evaluation tools report these subsets next to each other (none is dropped silently):

* ``all``                 every evaluated image (the historical number);
* ``deleaked``            without the leaked test covers' images (the headline number);
* ``deleaked_bit0_scope`` additionally without the two-plane stego images;
* ``two_plane_stego``     the two-plane stego images alone (detection rate only).

The list lives in ``data/split_exclusions.json`` (tracked), written by the audit tool with
``--write_exclusions``. Only test-side images are excluded: train/val partners of a leaked
cover were already used for training and threshold fitting.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXCLUSIONS_FILE = PROJECT_ROOT / "data" / "split_exclusions.json"

ALL = "all"
DELEAKED = "deleaked"
DELEAKED_BIT0 = "deleaked_bit0_scope"
TWO_PLANE = "two_plane_stego"
SUBSETS = (ALL, DELEAKED, DELEAKED_BIT0, TWO_PLANE)
SUBSET_DESCRIPTIONS = {
    ALL: "every evaluated image",
    DELEAKED: "without images on test covers that leak into train/val",
    DELEAKED_BIT0: "de-leaked, and without stego images that also change bit 1",
    TWO_PLANE: "only stego images whose payload also changes bit 1 (detection rate)",
}

_STEGO_COVER = re.compile(r"image_(\d+)_")
_CLEAN_COVER = re.compile(r"(\d+)\.png$", re.IGNORECASE)


def normalize_cover_id(value) -> str:
    """'04001', '4001' and 4001 compare equal; non-numeric IDs are kept as given."""
    text = str(value).strip()
    return str(int(text)) if text.isdigit() else text


def normalize_path(rel_path: str) -> str:
    return str(rel_path).replace("\\", "/")


def cover_id_from_path(rel_path: str) -> Optional[str]:
    """Cover ID from a dataset file name (image_<cover>_<family>_<n>.png or <cover>.png)."""
    name = Path(normalize_path(rel_path)).name
    m = _STEGO_COVER.search(name) or _CLEAN_COVER.search(name)
    return normalize_cover_id(m.group(1)) if m else None


@dataclass(frozen=True)
class SplitExclusions:
    leaked_cover_ids: FrozenSet[str] = frozenset()
    two_plane_paths: FrozenSet[str] = frozenset()
    source: Dict = field(default_factory=dict)
    path: Optional[str] = None

    @property
    def empty(self) -> bool:
        return not self.leaked_cover_ids and not self.two_plane_paths

    def is_leaked(self, rel_path: str, cover_id=None) -> bool:
        cid = normalize_cover_id(cover_id) if cover_id not in (None, "") else cover_id_from_path(rel_path)
        return cid in self.leaked_cover_ids

    def is_two_plane(self, rel_path: str) -> bool:
        return normalize_path(rel_path) in self.two_plane_paths

    def tag(self, rel_path: str, cover_id=None) -> str:
        """One label per image for prediction tables: leaked_cover, two_plane or in_scope."""
        if self.is_leaked(rel_path, cover_id):
            return "leaked_cover"
        return "two_plane" if self.is_two_plane(rel_path) else "in_scope"

    def masks(self, rel_paths: Sequence[str], labels: Sequence[int],
              cover_ids: Optional[Sequence] = None) -> Dict[str, np.ndarray]:
        """Boolean masks for every subset in SUBSETS, aligned with the inputs."""
        ids = cover_ids if cover_ids is not None else [None] * len(rel_paths)
        leaked = np.array([self.is_leaked(p, c) for p, c in zip(rel_paths, ids)], dtype=bool)
        two = np.array([self.is_two_plane(p) for p in rel_paths], dtype=bool)
        stego = np.asarray(labels, dtype=int) == 1
        return {ALL: np.ones(len(rel_paths), dtype=bool), DELEAKED: ~leaked,
                DELEAKED_BIT0: ~leaked & ~two, TWO_PLANE: two & stego}

    def describe(self) -> Dict:
        return {"file": self.path, "leaked_test_covers": len(self.leaked_cover_ids),
                "two_plane_stego": len(self.two_plane_paths),
                "audit_run_utc": self.source.get("audit_run_utc"),
                "subsets": SUBSET_DESCRIPTIONS}


def load_exclusions(path=None, required: bool = False) -> SplitExclusions:
    """Read the exclusion list; a missing default file gives an empty list unless required."""
    file = Path(path) if path else DEFAULT_EXCLUSIONS_FILE
    if not file.is_file():
        if required or path:
            raise FileNotFoundError(f"exclusion list not found: {file}")
        return SplitExclusions(source={"note": f"no exclusion list at {file}"})
    data = json.loads(file.read_text(encoding="utf-8"))
    if data.get("format") != 1:
        raise ValueError(f"{file}: unsupported exclusion list format {data.get('format')!r}")
    return SplitExclusions(
        leaked_cover_ids=frozenset(normalize_cover_id(c["cover_id"]) for c in data["leaked_test_covers"]),
        two_plane_paths=frozenset(normalize_path(s["rel_path"]) for s in data["two_plane_stego"]),
        source={k: v for k, v in data.items() if k not in ("leaked_test_covers", "two_plane_stego")},
        path=_display_path(file))


def _display_path(file: Path) -> str:
    """Project-relative path for reports (no absolute local paths)."""
    try:
        return file.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return file.name


def build_exclusions(records: Iterable[Dict], near: Dict, test_group: str = "test",
                     audit_run_utc: Optional[str] = None) -> Dict:
    """Exclusion-list JSON from split-hygiene records and its near-duplicate result."""
    records = list(records)
    by_path = {r["rel_path"]: r for r in records}
    leaked: Dict[str, List[Dict]] = {}
    shown_id: Dict[str, str] = {}

    def add(test_path: str, other_path: str, kind: str, **extra):
        raw = str(by_path[test_path]["cover_id"])
        cid = normalize_cover_id(raw)
        shown_id.setdefault(cid, raw)
        leaked.setdefault(cid, []).append({"test_path": test_path, "match_path": other_path,
                                           "match_group": by_path[other_path]["group"],
                                           "kind": kind, **extra})

    for cand in near.get("candidates", []):
        if not cand.get("confirmed"):
            continue
        ends = [(cand["path_a"], cand["group_a"]), (cand["path_b"], cand["group_b"])]
        for (p, g), (q, _) in (ends, ends[::-1]):
            if g == test_group:
                add(p, q, "identical" if cand.get("psnr_db") is None else "near_duplicate",
                    phash_distance=cand["phash_distance"], psnr_db=cand.get("psnr_db"))
    # Pixel-identical covers are also confirmed candidates (pHash distance 0, PSNR inf);
    # stego duplicates across groups would be listed here as well.
    by_hash: Dict[str, List[Dict]] = {}
    for r in records:
        if r.get("pixel_sha256"):
            by_hash.setdefault(r["pixel_sha256"], []).append(r)
    for recs in by_hash.values():
        tests = [r for r in recs if r["group"] == test_group]
        others = [r for r in recs if r["group"] != test_group]
        for t in tests:
            for o in others:
                cid = normalize_cover_id(t["cover_id"])
                if not any(m["match_path"] == o["rel_path"] for m in leaked.get(cid, [])):
                    add(t["rel_path"], o["rel_path"], "identical")
    two_plane = sorted(({"rel_path": r["rel_path"], "manifests": r.get("manifests"),
                         "family": r.get("family"), "high_changed": r.get("high_changed")}
                        for r in records if r.get("pair_status") == "changes_above_lsb"),
                       key=lambda s: s["rel_path"])
    return {
        "format": 1,
        "audit_tool": "tools/audit_split_hygiene.py",
        "audit_run_utc": audit_run_utc,
        "rule": ("leaked_test_covers: test covers with a pixel-identical or confirmed near-duplicate "
                 "(pHash <= %d bits and PSNR >= %.0f dB) cover in another split; every test image on "
                 "such a cover is excluded from 'deleaked' metrics. two_plane_stego: stego images that "
                 "change bit 1 as well as bit 0; kept as positives, reported separately."
                 % (near.get("candidate_max_distance", 0), near.get("min_psnr_db", 0))),
        "leaked_test_covers": [{"cover_id": shown_id[cid], "matches": leaked[cid]}
                               for cid in sorted(leaked, key=lambda c: (len(c), c))],
        "two_plane_stego": two_plane,
    }
