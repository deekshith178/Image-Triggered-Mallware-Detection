"""
Local evaluation of the Colab-trained robust SRNet against run2 on identical images.

For each image, each model is scored once through the service's own predictor
(`predict_spatial_dl`, 4-tile inference). Two aggregations are derived from the same pass:
    plain  - max over all tiles (what the Colab notebook measured)
    skip   - max over non-near-uniform tiles (what the service does since 2026-10-16)
An image whose tiles are all near-uniform has no `skip` score; it counts as 0 there.

Operating thresholds are chosen on a VALIDATION sample (FPR <= 1% on its clean images)
and then applied unchanged to the TEST sample. Also measured: false alarms on x2 upscaled
clean test images (nearest, bicubic) and synthetic variants embedded into test covers.

    .venv-gpu/Scripts/python tools/evaluate_new_models.py --out reports/new_models_eval
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.metrics import roc_auc_score  # noqa: E402

from app.spatial_dl import synth  # noqa: E402
from app.spatial_dl.predict import predict_spatial_dl  # noqa: E402
from app.threat.extract import extract_lsb_payload  # noqa: E402

MODELS = {"run2": "models/spatial_srnet.pt", "robust": "models/spatial_srnet_robust.pt"}


def load(rel):
    return np.array(Image.open(os.path.join(ROOT, rel)).convert("RGB"), dtype=np.uint8)


def sample(manifest, n_clean, n_family, seed):
    with open(os.path.join(ROOT, manifest), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rng = np.random.default_rng(seed)
    out = []
    clean = [r for r in rows if r["label"] == "0"]
    out += [clean[i] for i in rng.choice(len(clean), min(n_clean, len(clean)), replace=False)]
    for fam in sorted({r["algorithm"] for r in rows if r["label"] == "1"}):
        fr = [r for r in rows if r["algorithm"] == fam]
        out += [fr[i] for i in rng.choice(len(fr), min(n_family, len(fr)), replace=False)]
    return out


def score(img):
    """{model: (plain, skip)} for one image."""
    res = {}
    for name, path in MODELS.items():
        r = predict_spatial_dl(img, model_path=os.path.join(ROOT, path), tiled=True)
        tiles = [t for t in (r.get("tile_scores") or []) if t is not None]
        plain = max(tiles) if tiles else 0.0
        skip = float(r["score"]) if r.get("score") is not None else 0.0
        res[name] = (plain, skip)
    return res


def auc(y, p):
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


def threshold_at_fpr(clean_scores, fpr=0.01):
    s = np.sort(np.asarray(clean_scores))[::-1]
    k = int(np.floor(fpr * len(s)))
    return float(np.nextafter(s[k], 1.0)) if k < len(s) else 0.0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/new_models_eval")
    ap.add_argument("--val_clean", type=int, default=300)
    ap.add_argument("--val_family", type=int, default=100)
    ap.add_argument("--test_clean", type=int, default=400)
    ap.add_argument("--test_family", type=int, default=200)
    ap.add_argument("--upscaled", type=int, default=100)
    ap.add_argument("--synthetic", type=int, default=100)
    args = ap.parse_args(argv)
    os.makedirs(os.path.join(ROOT, args.out), exist_ok=True)
    t0 = time.time()

    def run(rows, tag):
        recs = []
        for r in rows:
            s = score(load(r["rel_path"]))
            recs.append({"split": tag, "rel_path": r["rel_path"], "label": int(r["label"]),
                         "family": r["algorithm"],
                         **{f"{m}_{a}": round(s[m][i], 6) for m in MODELS for i, a in enumerate(("plain", "skip"))}})
        return recs

    val = run(sample("data/processed/manifest_val.csv", args.val_clean, args.val_family, 11), "val")
    test = run(sample("data/processed/manifest_test.csv", args.test_clean, args.test_family, 12), "test")
    print(f"scored val {len(val)} / test {len(test)} in {time.time() - t0:.0f}s", flush=True)

    # Upscaled clean test covers (not in the test sample above).
    rng = np.random.default_rng(13)
    with open(os.path.join(ROOT, "data/processed/manifest_test.csv"), newline="", encoding="utf-8") as f:
        clean_rows = [r for r in csv.DictReader(f) if r["label"] == "0"]
    picked = [clean_rows[i] for i in rng.choice(len(clean_rows), args.upscaled, replace=False)]
    upscaled = {}
    for method, name in ((Image.NEAREST, "nearest_x2"), (Image.BICUBIC, "bicubic_x2")):
        scores = []
        for r in picked:
            img = load(r["rel_path"])
            big = np.array(Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), method), dtype=np.uint8)
            scores.append(score(big))
        upscaled[name] = scores
    print(f"upscaled done {time.time() - t0:.0f}s", flush=True)

    # Synthetic variants on test covers; payloads recovered from train stego (in memory only).
    with open(os.path.join(ROOT, "data/processed/manifest_train.csv"), newline="", encoding="utf-8") as f:
        train_stego = [r for r in csv.DictReader(f) if r["label"] == "1"]
    payloads = []
    for i in rng.choice(len(train_stego), 200, replace=False):
        x = extract_lsb_payload(load(train_stego[i]["rel_path"]))
        if x["found"]:
            payloads.append(x["payload"])
    synthetic = {}
    for variant in synth.VARIANTS:
        scores = []
        for _ in range(args.synthetic):
            cover = load(clean_rows[int(rng.integers(0, len(clean_rows)))]["rel_path"])
            stego = synth.embed(cover, payloads[int(rng.integers(0, len(payloads)))], variant, rng)[0]
            scores.append(score(stego))
        synthetic[variant] = scores
    print(f"synthetic done {time.time() - t0:.0f}s", flush=True)

    summary = {"samples": {"val": len(val), "test": len(test), "upscaled_each": args.upscaled,
                           "synthetic_each": args.synthetic},
               "threshold_rule": "per model/aggregation: FPR <= 1% on the validation clean sample",
               "results": {}}
    test_clean = [r for r in test if r["label"] == 0]
    for m in MODELS:
        for a in ("plain", "skip"):
            key = f"{m}_{a}"
            thr = threshold_at_fpr([r[key] for r in val if r["label"] == 0])
            fams = {}
            for fam in sorted({r["family"] for r in test if r["label"] == 1}):
                st = [r for r in test if r["family"] == fam]
                y = [0] * len(test_clean) + [1] * len(st)
                p = [r[key] for r in test_clean] + [r[key] for r in st]
                fams[fam] = {"auc": round(auc(y, p), 4),
                             "tpr_pct": round(100 * np.mean([r[key] >= thr for r in st]), 2)}
            y = [r["label"] for r in test]
            p = [r[key] for r in test]
            idx = 0 if a == "plain" else 1
            neg = [r[key] for r in test_clean]
            syn = {}
            for v, sc in synthetic.items():
                pos = [s[m][idx] for s in sc]
                syn[v] = {"auc_vs_test_clean": round(auc([0] * len(neg) + [1] * len(pos), neg + pos), 4),
                          "tpr_pct": round(100 * np.mean([s >= thr for s in pos]), 2)}
            summary["results"][key] = {
                "val_threshold": round(thr, 6),
                "test_auc": round(auc(y, p), 4),
                "test_clean_fpr_pct": round(100 * np.mean([s >= thr for s in neg]), 2),
                "test_tpr_pct": round(100 * np.mean([r[key] >= thr for r in test if r["label"] == 1]), 2),
                "per_family": fams,
                "upscaled_fpr_pct": {n: round(100 * np.mean([s[m][idx] >= thr for s in sc]), 2)
                                     for n, sc in upscaled.items()},
                "synthetic": syn,
            }
    summary["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(ROOT, args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ROOT, args.out, "scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list((val + test)[0].keys()))
        w.writeheader()
        w.writerows(val + test)
    print(json.dumps(summary["results"], indent=1))


if __name__ == "__main__":
    main()
