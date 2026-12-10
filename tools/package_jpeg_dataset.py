"""
Package the ALASKA JPEG stego dataset for Google Colab (StegoShield_Colab_JPEG.ipynb).

Splits are made here, not in Colab, so they are fixed and reproducible:
  * one group per cover index: the cover and its J-UNIWARD / UERD / nsF5 versions share a split;
  * covers that are perceptual near-duplicates (split-hygiene rule: pHash <= 6 of 64 bits and
    PSNR >= 30 dB) are merged into one group first, so burst shots cannot straddle splits;
  * groups are shuffled with seed 42 and cut 70 / 15 / 15 into train / val / test.

Only covers whose three stego files exist and are verified in stego_manifest.csv are used.

Writes <root>/splits.csv and a ZIP (stored, JPEGs do not compress) with the layout
  alaska_jpeg/covers/<index>.jpg
  alaska_jpeg/stego/<METHOD>/<index>.jpg
  alaska_jpeg/splits.csv
  alaska_jpeg/README.txt
Upload the ZIP to Google Drive as MyDrive/StegoShield/alaska_jpeg_stego.zip.

  .venv/Scripts/python tools/package_jpeg_dataset.py --workers 8
"""

import argparse
import csv
import json
import random
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import split_hygiene as sh  # noqa: E402
from app.robustness.payload import load_rgb  # noqa: E402

METHODS = ("JUNIWARD", "UERD", "nsF5")
SEED = 42
FRACTIONS = (0.70, 0.15, 0.15)
DEFAULT_ROOT = PROJECT_ROOT / "data" / "raw" / "alaska_qf75_gray512"
DEFAULT_ZIP = PROJECT_ROOT / "data" / "raw" / "alaska_jpeg_stego.zip"
README = """ALASKA JPEG stego dataset for StegoShield (built {built}).

Covers: {n_covers} images from ALASKA v2, 512 x 512 grayscale JPEG, quality 75
  (https://alaska.utt.fr, set ALASKA_v2_JPG_512_QF75_GrayScale, seeded random subset).
  Licence: CC BY-NC-ND 4.0 - research and education with credit; no commercial use;
  do not redistribute this archive or images derived from it.
Stego: J-UNIWARD, UERD and nsF5 at 0.4 bits per non-zero AC coefficient, simulated with
  conseal 2025.11 (jpeglib 1.0.2), one deterministic seed per (cover, method); only the
  luma DCT coefficients differ from the cover, with the same quantisation table.
splits.csv: rel_path, label (0 cover / 1 stego), method, cover, group, split.
  Grouped by cover (near-duplicate covers merged), seed 42, 70 / 15 / 15.
Built by tools/package_jpeg_dataset.py and tools/generate_jpeg_stego.py.
"""


def _hash(path):
    return path, sh.perceptual_hash(load_rgb(path))


def verified_covers(root: Path):
    with open(root / "stego_manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ok = defaultdict(set)
    for r in rows:
        if r["status"] in ("written", "present"):
            ok[r["cover"]].add(r["method"])
    return sorted(c for c, ms in ok.items()
                  if set(METHODS) <= ms and (root / "covers" / f"{c}.jpg").is_file()
                  and all((root / "stego" / m / f"{c}.jpg").is_file() for m in METHODS))


def group_near_duplicates(root: Path, covers, workers):
    paths = [str(root / "covers" / f"{c}.jpg") for c in covers]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        hashes = dict(pool.map(_hash, paths, chunksize=64))
    h = np.array([hashes[p] for p in paths], dtype=np.uint64)
    parent = list(range(len(covers)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = []
    for i in range(len(covers)):
        d = sh.hamming_to_many(int(h[i]), h[i + 1:])
        for j in (np.flatnonzero(d <= sh.PHASH_CANDIDATE_MAX_DISTANCE) + i + 1).tolist():
            value = sh.psnr(load_rgb(paths[i]), load_rgb(paths[j]))
            confirmed = bool(value >= sh.NEAR_DUPLICATE_MIN_PSNR_DB)
            pairs.append({"a": covers[i], "b": covers[j], "phash_distance": int(d[j - i - 1]),
                          "psnr_db": None if np.isinf(value) else round(float(value), 2), "confirmed": confirmed})
            if confirmed:
                parent[find(i)] = find(j)
    return {c: covers[find(i)] for i, c in enumerate(covers)}, pairs


def assign_splits(groups):
    keys = sorted(set(groups.values()))
    random.Random(SEED).shuffle(keys)
    n_train = round(FRACTIONS[0] * len(keys))
    n_val = round(FRACTIONS[1] * len(keys))
    return {g: ("train" if i < n_train else "val" if i < n_train + n_val else "test") for i, g in enumerate(keys)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--zip", default=str(DEFAULT_ZIP))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    root, zip_path = Path(args.root), Path(args.zip)
    t0 = time.time()
    covers = verified_covers(root)
    if not covers:
        raise SystemExit("no cover has all three verified stego files; run tools/generate_jpeg_stego.py first")
    groups, pairs = group_near_duplicates(root, covers, args.workers)
    split_of = assign_splits(groups)
    rows = []
    for c in covers:
        g, s = groups[c], split_of[groups[c]]
        rows.append({"rel_path": f"covers/{c}.jpg", "label": 0, "method": "cover", "cover": c, "group": g, "split": s})
        rows += [{"rel_path": f"stego/{m}/{c}.jpg", "label": 1, "method": m, "cover": c, "group": g, "split": s}
                 for m in METHODS]
    fields = ["rel_path", "label", "method", "cover", "group", "split"]
    with open(root / "splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    counts = {s: sum(1 for c in covers if split_of[groups[c]] == s) for s in ("train", "val", "test")}
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED) as z:
        for r in rows:
            z.write(root / r["rel_path"], f"alaska_jpeg/{r['rel_path']}")
        z.write(root / "splits.csv", "alaska_jpeg/splits.csv")
        z.writestr("alaska_jpeg/README.txt", README.format(
            built=time.strftime("%Y-%m-%d", time.gmtime()), n_covers=len(covers)))
    tmp.replace(zip_path)
    summary = {"covers": len(covers), "images": len(rows), "groups": len(set(groups.values())),
               "near_duplicate_pairs_confirmed": sum(p["confirmed"] for p in pairs),
               "near_duplicate_candidates": len(pairs), "covers_per_split": counts,
               "zip": zip_path.name, "zip_bytes": zip_path.stat().st_size, "seed": SEED,
               "seconds": round(time.time() - t0, 1)}
    (root / "package_summary.json").write_text(json.dumps(dict(summary, pairs=pairs), indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
