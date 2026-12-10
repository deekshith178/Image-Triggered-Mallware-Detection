"""
Prepare the external clean-image fit / validation set (COCO val2017 + DIV2K HR).

Steps (all fixed before the run):

1. Extract the downloaded archives (user-approved 2026-10-22) safely: only members named
   ``val2017/<digits>.jpg``, ``DIV2K_train_HR/<4 digits>.png`` or ``DIV2K_valid_HR/<4 digits>.png``
   are written, by name, into data/raw/independent_clean/{coco_val2017,div2k}/. Nothing in
   the archives is executed. Archive SHA-256 values are recorded.
2. Overlap check with the split-hygiene rule (pHash <= 6 of 64 bits and PSNR >= 30 dB): every
   external image against the NINJA covers (QF90, one per source), the project dataset's
   8,000 clean covers, and the other external images. An image that matches NINJA or the
   project dataset is dropped; near-duplicate external images are kept together.
3. Sample: all remaining DIV2K images and a seeded random 1,500 COCO images (seed 42).
4. Split 50 / 50 into fit and val by group, stratified by dataset (seed 42).

Writes data/raw/independent_clean/fit_val_manifest.csv (rel_path, dataset, group, split) and
reports/independent_clean/external/prepare_summary.json. No image content is reported.

  .venv/Scripts/python -I tools/prepare_external_clean.py --workers 8
"""

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import split_hygiene as sh  # noqa: E402
from app.robustness.payload import load_rgb  # noqa: E402

SEED = 42
COCO_SAMPLE = 1500
ARCHIVES = {
    "coco_val2017": ("coco_val2017/val2017.zip", re.compile(r"^val2017/(\d+\.jpg)$")),
    "div2k_train": ("div2k_train_hr/DIV2K_train_HR.zip", re.compile(r"^DIV2K_train_HR/(\d{4}\.png)$")),
    "div2k_valid": ("div2k_valid_hr/DIV2K_valid_HR.zip", re.compile(r"^DIV2K_valid_HR/(\d{4}\.png)$")),
}
TARGET = {"coco_val2017": "coco_val2017", "div2k_train": "div2k", "div2k_valid": "div2k"}
MAX_MEMBER_BYTES = 64 << 20


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def extract(downloads: Path, dest: Path):
    """Write only expected image members, by validated name; return per-archive facts."""
    facts = {}
    for key, (rel, pattern) in ARCHIVES.items():
        archive = downloads / rel
        if not archive.is_file():
            raise SystemExit(f"missing archive {archive}")
        out_dir = dest / TARGET[key]
        out_dir.mkdir(parents=True, exist_ok=True)
        written = skipped = 0
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                m = pattern.match(info.filename)
                if not m or info.file_size > MAX_MEMBER_BYTES:
                    skipped += 1
                    continue
                target = out_dir / m.group(1)
                if not target.is_file() or target.stat().st_size != info.file_size:
                    with zf.open(info) as src, open(target, "wb") as dst:
                        dst.write(src.read(MAX_MEMBER_BYTES + 1))
                written += 1
        facts[key] = {"archive": rel, "bytes": archive.stat().st_size, "sha256": sha256_file(archive),
                      "images": written, "other_members_skipped": skipped}
        print(f"{key}: {written} images, {skipped} other members skipped", flush=True)
    return facts


def _hash_one(path):
    try:
        rgb = load_rgb(path)
        return str(path), sh.perceptual_hash(rgb), rgb.shape, ""
    except Exception as e:
        return str(path), None, None, f"{type(e).__name__}: {e}"


def hash_all(paths, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_hash_one, paths, chunksize=16))


def confirm(a: str, b: str) -> tuple:
    value = sh.psnr(load_rgb(a), load_rgb(b))
    return bool(value >= sh.NEAR_DUPLICATE_MIN_PSNR_DB), (None if np.isinf(value) else round(float(value), 2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--downloads", default=str(PROJECT_ROOT / "data" / "raw" / "downloads"))
    ap.add_argument("--dest", default=str(PROJECT_ROOT / "data" / "raw" / "independent_clean"))
    ap.add_argument("--ninja", default=str(PROJECT_ROOT / "jpeg dataset" / "NINJA"))
    ap.add_argument("--manifest_dir", default=str(PROJECT_ROOT / "data" / "processed"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "independent_clean" / "external"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    t0 = time.time()
    dest, out = Path(args.dest), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    archives = extract(Path(args.downloads), dest)
    external = sorted(p for d in ("coco_val2017", "div2k") for p in (dest / d).iterdir() if p.is_file())
    ninja = sorted((Path(args.ninja) / "Raw" / "Cover" / "QF90").glob("*/*.jpg"))
    project = []
    for name in ("train", "val", "test"):
        with open(Path(args.manifest_dir) / f"manifest_{name}.csv", newline="", encoding="utf-8") as f:
            project += [PROJECT_ROOT / r["rel_path"] for r in csv.DictReader(f) if r["label"] == "0"]
    print(f"hashing {len(external)} external, {len(ninja)} NINJA, {len(project)} project covers", flush=True)
    results = {"external": hash_all(external, args.workers), "ninja": hash_all(ninja, args.workers),
               "project": hash_all(project, args.workers)}
    unreadable = [p for p, h, _, e in results["external"] if h is None]
    ext = [(p, h) for p, h, _, _ in results["external"] if h is not None]
    refs = {k: [(p, h) for p, h, _, _ in results[k] if h is not None] for k in ("ninja", "project")}

    drop, matches = {}, []
    for ref_name, ref in refs.items():
        ref_h = np.array([h for _, h in ref], dtype=np.uint64)
        for p, h in ext:
            d = sh.hamming_to_many(h, ref_h)
            for j in np.flatnonzero(d <= sh.PHASH_CANDIDATE_MAX_DISTANCE).tolist():
                ok, value = confirm(p, ref[j][0])
                matches.append({"external": Path(p).relative_to(dest).as_posix(), "reference": ref_name,
                                "reference_path": Path(ref[j][0]).name, "phash_distance": int(d[j]),
                                "psnr_db": value, "confirmed": ok})
                if ok:
                    drop[p] = ref_name
    # Near duplicates inside the external set: union-find groups.
    parent = {p: p for p, _ in ext}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ext_h = np.array([h for _, h in ext], dtype=np.uint64)
    internal = 0
    for i, (p, h) in enumerate(ext):
        d = sh.hamming_to_many(h, ext_h[i + 1:])
        for j in np.flatnonzero(d <= sh.PHASH_CANDIDATE_MAX_DISTANCE).tolist():
            q = ext[i + 1 + j][0]
            ok, _ = confirm(p, q)
            if ok:
                internal += 1
                parent[find(p)] = find(q)

    kept = [p for p, _ in ext if p not in drop]
    dataset = {p: ("div2k" if Path(p).parent.name == "div2k" else "coco_val2017") for p in kept}
    rng = random.Random(SEED)
    coco = sorted(p for p in kept if dataset[p] == "coco_val2017")
    sample = sorted(p for p in kept if dataset[p] == "div2k") + sorted(rng.sample(coco, min(COCO_SAMPLE, len(coco))))
    groups = defaultdict(list)
    for p in sample:
        groups[(dataset[p], find(p))].append(p)
    split_of = {}
    for ds in ("div2k", "coco_val2017"):
        keys = sorted(k for k in groups if k[0] == ds)
        rng.shuffle(keys)
        for i, k in enumerate(keys):
            split_of[k] = "fit" if i < len(keys) // 2 else "val"
    rows = []
    for k, ps in groups.items():
        gid = Path(k[1]).relative_to(dest).as_posix()
        for p in ps:
            rows.append({"rel_path": Path(p).relative_to(dest).as_posix(), "dataset": k[0],
                         "group": gid, "split": split_of[k]})
    rows.sort(key=lambda r: r["rel_path"])
    with open(dest / "fit_val_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "dataset", "group", "split"])
        w.writeheader()
        w.writerows(rows)
    counts = defaultdict(int)
    for r in rows:
        counts[f"{r['split']}/{r['dataset']}"] += 1
    summary = {
        "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "archives": archives,
        "external_images": len(external), "unreadable": [Path(p).name for p in unreadable],
        "references": {"ninja_qf90_covers": len(refs["ninja"]), "project_clean_covers": len(refs["project"])},
        "rule": f"pHash <= {sh.PHASH_CANDIDATE_MAX_DISTANCE} and PSNR >= {sh.NEAR_DUPLICATE_MIN_PSNR_DB} dB",
        "dropped": {"total": len(drop), "matched_ninja": sum(v == "ninja" for v in drop.values()),
                    "matched_project": sum(v == "project" for v in drop.values())},
        "candidates": matches, "internal_near_duplicate_pairs": internal,
        "sample": {"div2k": sum(r["dataset"] == "div2k" for r in rows),
                   "coco_val2017": sum(r["dataset"] == "coco_val2017" for r in rows), "seed": SEED},
        "split_counts": dict(sorted(counts.items())), "seconds": round(time.time() - t0, 1),
    }
    (out / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("external_images", "dropped", "internal_near_duplicate_pairs",
                                               "sample", "split_counts")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
