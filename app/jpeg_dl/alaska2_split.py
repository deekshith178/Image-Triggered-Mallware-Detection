"""
Subset selection and split hygiene for the ALASKA2 (Kaggle) JPEGs, shared by
tools/package_alaska2.py and StegoShield_Colab_JPEG_DCTR_alaska2.ipynb (which embeds this
file verbatim), so the PC and Colab build the same kind of splits.

  * near-duplicate photos (64-bit DCT perceptual hash within 6 bits, confirmed by luma PSNR
    >= 30 dB, the project's split-hygiene rule) are merged into one group;
  * a photo that also exists in the grayscale ALASKA set (same number, luma correlation
    0.98-1.00, checked 2026-10-27) keeps that set's split, so the grayscale test photos can
    never be training data here; a group touching several inherited splits takes the most
    protected one (test > val > train);
  * the remaining groups get a seeded 70/15/15 split, stratified by JPEG quality;
  * a seeded subset per split and quality.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image

PHASH_MAX_DISTANCE = 6
NEAR_DUPLICATE_MIN_PSNR_DB = 30.0
PROTECTION = {"test": 2, "val": 1, "train": 0}
FRACTIONS = (0.70, 0.15, 0.15)


def phash64(luma: np.ndarray) -> int:
    """64-bit DCT hash: 32x32 grey, 8x8 lowest frequencies, bit = coefficient > median (DC excluded)."""
    from scipy.fft import dctn
    grey = Image.fromarray(np.asarray(luma, dtype=np.uint8)).resize((32, 32), Image.Resampling.LANCZOS)
    low = dctn(np.asarray(grey, dtype=np.float64), type=2, norm="ortho")[:8, :8].reshape(-1)
    median = np.median(low[1:])
    value = 0
    for bit in low > median:
        value = (value << 1) | int(bit)
    return value


def psnr_db(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * float(np.log10(255.0 ** 2 / mse))


_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _hamming_to_many(value: int, others: np.ndarray) -> np.ndarray:
    xor = np.bitwise_xor(others, np.uint64(value))
    return _POPCOUNT[xor.view(np.uint8)].reshape(-1, 8).sum(axis=1)


def near_duplicate_roots(ids: Sequence[str], hashes: Dict[str, int],
                         load_luma: Callable[[str], np.ndarray]) -> Tuple[Dict[str, str], List[dict]]:
    """Union-find over hash candidates confirmed by PSNR. Returns (root id per id, candidate pairs)."""
    h = np.array([hashes[i] for i in ids], dtype=np.uint64)
    parent = list(range(len(ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    for i in range(len(ids)):
        d = _hamming_to_many(int(h[i]), h[i + 1:])
        for j in (np.flatnonzero(d <= PHASH_MAX_DISTANCE) + i + 1).tolist():
            value = psnr_db(load_luma(ids[i]), load_luma(ids[j]))
            confirmed = bool(value >= NEAR_DUPLICATE_MIN_PSNR_DB)
            pairs.append({"a": ids[i], "b": ids[j], "phash_distance": int(d[j - i - 1]),
                          "psnr_db": None if np.isinf(value) else round(float(value), 2), "confirmed": confirmed})
            if confirmed:
                parent[find(i)] = find(j)
    return {c: ids[find(k)] for k, c in enumerate(ids)}, pairs


def merge_by_label(root_of: Dict[str, str], label_of: Dict[str, str]) -> None:
    """Ids that share a label (e.g. a grayscale-set group) get the same root, in place."""
    first = {}
    for c in list(root_of):
        lab = label_of.get(c)
        if lab is None:
            continue
        if lab not in first:
            first[lab] = root_of[c]
            continue
        old, new = root_of[c], first[lab]
        if old != new:
            for k, v in root_of.items():
                if v == old:
                    root_of[k] = new


def assign_splits(ids: Sequence[str], quality: Dict[str, int], root_of: Dict[str, str],
                  inherited_split: Dict[str, str], seed: int):
    """Split per group. Returns (split of each group root, inherited group roots, conflicts)."""
    members = defaultdict(list)
    for c in ids:
        members[root_of[c]].append(c)
    split, inherited, conflicts = {}, set(), []
    fresh = defaultdict(list)                      # quality of the group's first member -> group roots
    for g, cs in sorted(members.items()):
        known = {inherited_split[c] for c in cs if c in inherited_split}
        if known:
            pick = max(known, key=PROTECTION.get)
            if len(known) > 1:
                conflicts.append({"group": g, "members": sorted(cs), "splits": sorted(known), "chosen": pick})
            split[g] = pick
            inherited.add(g)
        else:
            fresh[quality[sorted(cs)[0]]].append(g)
    for q, groups in sorted(fresh.items()):
        groups = sorted(groups)
        random.Random(f"{seed}:{q}").shuffle(groups)
        n_train, n_val = round(FRACTIONS[0] * len(groups)), round(FRACTIONS[1] * len(groups))
        for i, g in enumerate(groups):
            split[g] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return split, inherited, conflicts


def select_subset(ids: Iterable[str], quality: Dict[str, int], split: Dict[str, str],
                  per_split: Dict[str, int], seed: int) -> List[str]:
    """Seeded covers per (split, quality): at most per_split[split] each."""
    out = []
    ids = sorted(ids)
    for s in ("train", "val", "test"):
        for q in sorted(set(quality[c] for c in ids)):
            pool = [c for c in ids if split[c] == s and quality[c] == q]
            out += random.Random(f"{seed}:{s}:{q}").sample(pool, min(per_split[s], len(pool)))
    return sorted(out)
