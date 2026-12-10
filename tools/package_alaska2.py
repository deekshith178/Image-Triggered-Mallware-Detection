"""
Package the ALASKA2 (Kaggle) images for the per-quality DCTR notebook
(StegoShield_Colab_JPEG_DCTR_alaska2.ipynb).

Input: the extracted Kaggle folder with Cover/ (clean) and JMiPOD/, JUNIWARD/, UERD/ (stego),
the same file names in each. Test/ (no labels) and sample_submission.csv are not used.

Steps:
  1. inventory: identical names in the four folders; every cover's JPEG facts (quality from
     the tables, colour mode, size, chroma sampling, progressive);
  2. split hygiene (app/jpeg_dl/alaska2_split.py, shared with the Colab notebook): ALASKA2 photos with the number of a grayscale ALASKA cover are the same
     photo (luma correlation 0.98-1.00, checked 2026-10-27), so they keep that cover's split and
     group (data/raw/alaska_qf75_gray512/splits.csv). Perceptual near-duplicates (pHash <= 6 of
     64 bits confirmed by PSNR >= 30 dB, app/evaluation/split_hygiene.py) are merged into one
     group; a group touching several inherited splits takes the most protected one
     (test > val > train). The other groups get a seeded 70/15/15 split, stratified by quality;
  3. a seeded subset per split and quality (default 2,000 / 400 / 400 covers), each cover with
     its three stego versions; every selected stego file is checked against its cover (same
     quantisation tables, at least one changed DCT coefficient);
  4. outputs in --out: inventory.csv, splits_all.csv, splits.csv (selected images), stego_check.csv,
     near_duplicates.csv, summary.json and a stored zip `alaska2_subset.zip` (alaska2/<folder>/<id>.jpg
     plus alaska2/splits.csv) to upload to MyDrive/StegoShield/.

  .venv/Scripts/python -I tools/package_alaska2.py --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.jpeg_dl import alaska2_split as a2s  # noqa: E402  (shared with the Colab notebook)

FOLDERS = ("Cover", "JMiPOD", "JUNIWARD", "UERD")
METHODS = FOLDERS[1:]
DEFAULT_SRC = PROJECT_ROOT / "dataset" / "alaska" / "alaska2-image-steganalysis"
DEFAULT_GRAY_SPLITS = PROJECT_ROOT / "data" / "raw" / "alaska_qf75_gray512" / "splits.csv"
DEFAULT_OUT = PROJECT_ROOT / "data" / "raw" / "alaska2"
SEED = 42


def cover_facts(path):
    """JPEG facts and perceptual hash of one cover."""
    from PIL import Image
    from app.jpeg_dl.dctr import estimate_quality
    try:
        with Image.open(path) as im:
            quality, exact = estimate_quality(im.quantization[0])
            facts = {"quality": quality, "quality_exact": exact, "mode": im.mode,
                     "width": im.size[0], "height": im.size[1],
                     "sampling": "/".join(f"{h}x{v}" for _, h, v, _ in im.layer),
                     "progressive": bool(im.info.get("progressive") or im.info.get("progression"))}
        facts["error"] = ""
    except Exception as e:
        facts = {"error": f"{type(e).__name__}: {e}"}
    return Path(path).stem, facts


def _luma_hash(args):
    from app.jpeg_dl.dctr import read_jpeg_luma
    path, cid = args
    return cid, a2s.phash64(read_jpeg_luma(path)[0])


def check_stego(args):
    """Same quantisation tables as the cover and at least one changed DCT coefficient."""
    import jpeglib
    src, cid = args
    out = []
    c = jpeglib.read_dct(str(Path(src) / "Cover" / f"{cid}.jpg"))
    cc = [np.array(c.Y), np.array(c.Cb), np.array(c.Cr)]
    for m in METHODS:
        rec = {"cover": cid, "method": m}
        try:
            s = jpeglib.read_dct(str(Path(src) / m / f"{cid}.jpg"))
            ss = [np.array(s.Y), np.array(s.Cb), np.array(s.Cr)]
            if not np.array_equal(np.array(s.qt), np.array(c.qt)):
                raise ValueError("quantisation tables differ from the cover")
            diff = [a.astype(np.int32) - b for a, b in zip(ss, cc)]
            changes = [int(np.count_nonzero(d)) for d in diff]
            rec.update(changes_y=changes[0], changes_cb=changes[1], changes_cr=changes[2],
                       max_abs_change=int(max(np.abs(d).max() for d in diff)),
                       status="ok" if sum(changes) else "identical_to_cover")
        except Exception as e:
            rec["status"] = f"error: {type(e).__name__}: {e}"
        out.append(rec)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--gray_splits", default=str(DEFAULT_GRAY_SPLITS))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--train_per_qf", type=int, default=2000)
    ap.add_argument("--val_per_qf", type=int, default=400)
    ap.add_argument("--test_per_qf", type=int, default=400)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_covers", type=int, default=None, help="use only the first N cover ids (trial runs)")
    ap.add_argument("--no_zip", action="store_true")
    args = ap.parse_args(argv)
    src, out = Path(args.src), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    names = {}
    for d in FOLDERS:
        if not (src / d).is_dir():
            raise SystemExit(f"{src / d} not found")
        names[d] = {p.stem for p in (src / d).iterdir() if p.suffix.lower() == ".jpg"}
    ids = sorted(names["Cover"])
    if args.max_covers:
        ids = ids[:args.max_covers]
    for d in METHODS:
        if names[d] != names["Cover"]:
            raise SystemExit(f"{d}: {len(names[d] - names['Cover'])} extra / {len(names['Cover'] - names[d])} "
                             "missing names compared with Cover")
    print(f"inventory: {len(ids)} covers, names identical in {', '.join(FOLDERS)}", flush=True)

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        facts = dict(pool.map(cover_facts, [str(src / "Cover" / f"{c}.jpg") for c in ids], chunksize=64))
    print(f"cover facts read ({time.time() - t0:.0f} s)", flush=True)
    fields = ["cover", "quality", "quality_exact", "mode", "width", "height", "sampling", "progressive", "error"]
    with open(out / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for c in ids:
            w.writerow({"cover": c, **facts[c]})
    usable = [c for c in ids if not facts[c]["error"] and facts[c]["quality_exact"] and facts[c]["mode"] == "RGB"
              and (facts[c]["width"], facts[c]["height"]) == (512, 512)]
    quality = {c: facts[c]["quality"] for c in usable}

    gray = {}
    if Path(args.gray_splits).is_file():
        with open(args.gray_splits, newline="", encoding="utf-8") as f:
            gray = {r["cover"]: r for r in csv.DictReader(f) if r["method"] == "cover"}

    from PIL import Image
    from app.jpeg_dl.dctr import read_jpeg_luma

    def load_luma(c):
        return read_jpeg_luma(str(src / "Cover" / f"{c}.jpg"))[0]

    # The inventory's pHash is split_hygiene's (RGB); this module's own hash keeps the notebook and
    # the PC on one definition, so recompute it from the luma of the usable covers.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        hashes = dict(pool.map(_luma_hash, [(str(src / "Cover" / f"{c}.jpg"), c) for c in usable], chunksize=64))
    root_of, pairs = a2s.near_duplicate_roots(usable, hashes, load_luma)
    a2s.merge_by_label(root_of, {c: gray[c]["group"] for c in usable if c in gray})
    split_of_group, inherited, conflicts = a2s.assign_splits(
        usable, quality, root_of, {c: gray[c]["split"] for c in usable if c in gray}, SEED)
    split = {c: split_of_group[root_of[c]] for c in usable}
    with open(out / "near_duplicates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["a", "b", "phash_distance", "psnr_db", "confirmed"])
        w.writeheader()
        w.writerows(pairs)
    with open(out / "splits_all.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cover", "quality", "group", "split", "inherited"])
        w.writeheader()
        for c in usable:
            w.writerow({"cover": c, "quality": quality[c], "group": root_of[c], "split": split[c],
                        "inherited": root_of[c] in inherited})
    print(f"splits: {Counter(split.values())}; near-duplicate pairs confirmed "
          f"{sum(p['confirmed'] for p in pairs)} of {len(pairs)} candidates ({time.time() - t0:.0f} s)", flush=True)

    per = {"train": args.train_per_qf, "val": args.val_per_qf, "test": args.test_per_qf}
    selected = a2s.select_subset(usable, quality, split, per, SEED)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        checks = [r for recs in pool.map(check_stego, [(str(src), c) for c in selected], chunksize=16) for r in recs]
    bad = {r["cover"] for r in checks if r["status"] != "ok"}
    with open(out / "stego_check.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cover", "method", "changes_y", "changes_cb", "changes_cr",
                                          "max_abs_change", "status"], extrasaction="ignore")
        w.writeheader()
        w.writerows(checks)
    selected = [c for c in selected if c not in bad]
    rows = []
    for c in selected:
        for d in FOLDERS:
            rows.append({"rel_path": f"{d}/{c}.jpg", "label": int(d != "Cover"),
                         "method": "cover" if d == "Cover" else d, "cover": c, "group": root_of[c],
                         "split": split[c], "quality": quality[c]})
    with open(out / "splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "label", "method", "cover", "group", "split", "quality"])
        w.writeheader()
        w.writerows(rows)
    print(f"selected {len(selected)} covers / {len(rows)} images; stego check problems on {len(bad)} covers "
          f"({time.time() - t0:.0f} s)", flush=True)

    if not args.no_zip:
        tmp = out / "alaska2_subset.zip.part"
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED, allowZip64=True) as z:
            z.write(out / "splits.csv", "alaska2/splits.csv")
            for r in rows:
                z.write(src / r["rel_path"], f"alaska2/{r['rel_path']}")
        os.replace(tmp, out / "alaska2_subset.zip")

    summary = {
        "source": str(src.relative_to(PROJECT_ROOT)) if src.is_relative_to(PROJECT_ROOT) else str(src),
        "covers": len(ids), "usable_covers": len(usable), "excluded_covers": len(ids) - len(usable),
        "quality_counts": dict(Counter(quality.values())), "sampling": dict(Counter(facts[c].get("sampling") for c in usable)),
        "inherited_from_grayscale": sum(1 for c in usable if c in gray),
        "split_counts_all": dict(Counter(split.values())),
        "near_duplicate_candidates": len(pairs), "near_duplicate_confirmed": sum(p["confirmed"] for p in pairs),
        "split_conflicts": conflicts,
        "selected_covers": len(selected), "selected_images": len(rows),
        "selected_per_split_quality": {f"{s}/{q}": n for (s, q), n in
                                       Counter((split[c], quality[c]) for c in selected).items()},
        "stego_check_problem_covers": sorted(bad),
        "zip": None if args.no_zip else "alaska2_subset.zip",
        "zip_bytes": None if args.no_zip else (out / "alaska2_subset.zip").stat().st_size,
        "seed": SEED, "seconds": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "split_conflicts"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
