"""
Write a synthetic evasion test set: payloads recovered from TRAIN stego images, embedded
into TEST clean covers with app.spatial_dl.synth variants that the payload-structure rule
cannot see (offset, scattered, lsb_match, encrypted), plus the untouched covers as clean.

Used to measure what a decision setup does when the payload rule is evaded. Payload bytes
are only ever held in memory and in image LSBs; no text is written.

    .venv/Scripts/python tools/export_synthetic_variants.py --out reports/promotion_robust/synthetic_test --n 200
"""

import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.spatial_dl import synth  # noqa: E402
from app.threat.extract import extract_lsb_payload  # noqa: E402

VARIANTS = ("offset", "scattered", "lsb_match", "encrypted")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)
    out = os.path.join(ROOT, args.out)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    def rows(manifest):
        with open(os.path.join(ROOT, manifest), newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    train_stego = [r for r in rows("data/processed/manifest_train.csv") if r["label"] == "1"]
    payloads = []
    for i in rng.choice(len(train_stego), 400, replace=False):
        img = np.array(Image.open(os.path.join(ROOT, train_stego[i]["rel_path"])).convert("RGB"), dtype=np.uint8)
        x = extract_lsb_payload(img)
        if x["found"]:
            payloads.append(x["payload"])
    clean = [r for r in rows("data/processed/manifest_test.csv") if r["label"] == "0"]
    covers = [clean[i] for i in rng.choice(len(clean), args.n * (len(VARIANTS) + 1), replace=False)]

    records = []
    for k, r in enumerate(covers):
        cover = np.array(Image.open(os.path.join(ROOT, r["rel_path"])).convert("RGB"), dtype=np.uint8)
        group = k // args.n
        if group == 0:
            img, label, variant = cover, 0, "clean"
        else:
            variant = VARIANTS[group - 1]
            img = synth.embed(cover, payloads[int(rng.integers(0, len(payloads)))], variant, rng)[0]
            label = 1
        name = f"{variant}_{r['cover_id']}.png"
        Image.fromarray(img).save(os.path.join(out, name))
        records.append({"rel_path": os.path.relpath(os.path.join(out, name), ROOT).replace("\\", "/"),
                        "label": label, "algorithm": variant, "variant": variant, "cover_id": r["cover_id"]})
    with open(os.path.join(out, "manifest_synthetic.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(f"wrote {len(records)} images ({args.n} clean + {args.n} x {len(VARIANTS)} variants) to {args.out}")


if __name__ == "__main__":
    main()
