"""
Measure the experimental region localization (app/explain/localization.py).

1. CPU overhead: wall time of `localize_regions` (several batch sizes) next to the
   spatial-only prediction and the full `EnsembleDetector.analyze`, on synthetic images of
   several sizes.
2. Dataset-specific comparison with ground truth: on held-out test pairs, the true change
   mask is `(cover_rgb XOR stego_rgb) & 1` (this dataset changes only bit 0, writing
   sequentially from pixel (0,0)). Heatmaps and tile scores of the stego image are scored
   against that mask and against a "top rows" prior that knows the embedding order.

The comparison measures this dataset's sequential embedding only. It is not a general
localization accuracy, and the service does not report it as one.

Usage:
    .venv/Scripts/python tools/evaluate_localization.py --per-family 40 --out reports/localization
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from app.ensemble.fusion import EnsembleDetector  # noqa: E402
from app.explain.localization import localize_regions  # noqa: E402
from app.spatial_dl.predict import load_spatial_model, predict_spatial_dl  # noqa: E402

FAMILIES = ("ethereum", "url_ip", "powershell", "js", "html_js")
TOLERANCE_PX = 16  # one cell of SRNet layer11 for a 256 px tile


def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """Mann-Whitney AUC with average ranks for ties; None when one class is absent."""
    labels = labels.astype(bool).ravel()
    scores = scores.ravel().astype(np.float64)
    n_pos = int(labels.sum())
    n_neg = labels.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    boundaries = np.flatnonzero(np.diff(sorted_scores)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [scores.size]))
    for s, e in zip(starts, ends):
        ranks[order[s:e]] = (s + e + 1) / 2.0
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square dilation by `radius` pixels using a summed-area table."""
    h, w = mask.shape
    sat = np.pad(mask.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ys, xs = np.arange(h), np.arange(w)
    y0, y1 = np.clip(ys - radius, 0, h), np.clip(ys + radius + 1, 0, h)
    x0, x1 = np.clip(xs - radius, 0, w), np.clip(xs + radius + 1, 0, w)
    total = sat[y1][:, x1] - sat[y0][:, x1] - sat[y1][:, x0] + sat[y0][:, x0]
    return total > 0


def timed(fn, repeats):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(times), 1)


def measure_overhead(detector, model, device, sizes, batch_sizes, repeats):
    rows = []
    rng = np.random.default_rng(0)
    for side in sizes:
        img = rng.integers(0, 256, (side, side, 3), dtype=np.uint8)
        localize_regions(model, img, device=device, max_tiles=10 ** 6)  # warm-up
        row = {"image": f"{side}x{side}",
               "tiles": len(localize_regions(model, img, device=device, max_tiles=10 ** 6)["tiles"]),
               "spatial_predict_ms": timed(lambda: predict_spatial_dl(img), repeats),
               "full_analyze_ms": timed(lambda: detector.analyze(img, request_id="loc_bench"), repeats)}
        for b in batch_sizes:
            row[f"localize_b{b}_ms"] = timed(
                lambda: localize_regions(model, img, device=device, max_tiles=10 ** 6, batch_size=b), repeats)
        rows.append(row)
        print("overhead", row, flush=True)
    bench_png = os.path.join(PROJECT_ROOT, "app", "explain", "output", "loc_bench.png")
    if os.path.isfile(bench_png):
        os.remove(bench_png)
    return rows


def sample_pairs(manifest, per_family, seed):
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    covers = {r["cover_id"]: r["rel_path"] for r in rows if r["label"] == "0"}
    rng = np.random.default_rng(seed)
    pairs = []
    for family in FAMILIES:
        cands = [r for r in rows if r["label"] == "1" and r["algorithm"] == family
                 and r["cover_id"] in covers]
        for i in rng.choice(len(cands), size=min(per_family, len(cands)), replace=False):
            r = cands[int(i)]
            pairs.append((family, r["cover_id"], covers[r["cover_id"]], r["rel_path"]))
    return pairs


def evaluate_pairs(model, device, pairs):
    per_image = []
    for n, (family, cover_id, cover_path, stego_path) in enumerate(pairs, 1):
        cover = np.array(Image.open(os.path.join(PROJECT_ROOT, cover_path)).convert("RGB"), dtype=np.uint8)
        stego = np.array(Image.open(os.path.join(PROJECT_ROOT, stego_path)).convert("RGB"), dtype=np.uint8)
        rec = {"family": family, "cover_id": cover_id, "stego": os.path.basename(stego_path)}
        if cover.shape != stego.shape or np.any((cover ^ stego) & 0xFE):
            rec["excluded"] = "cover and stego differ beyond bit 0 (or in size)"
            per_image.append(rec)
            continue
        mask = ((cover ^ stego) & 1).any(axis=2)
        h, w = mask.shape
        res = localize_regions(model, stego, device=device, max_tiles=10 ** 6)
        heat = res["heatmap"]
        tiles = res["tiles"]
        has_payload = [bool(mask[t["box"]["top"]:t["box"]["top"] + t["box"]["height"],
                                 t["box"]["left"]:t["box"]["left"] + t["box"]["width"]].any()) for t in tiles]
        best = res["highest_score_tile_index"]
        peak_tile = int(np.argmax([t["relative_peak"] for t in tiles]))
        y, x = np.unravel_index(int(np.argmax(heat)), heat.shape)
        prior = np.repeat(1.0 - np.arange(h, dtype=np.float32)[:, None] / h, w, axis=1)
        rec.update(
            changed_pixels=int(mask.sum()),
            payload_rows=int(np.flatnonzero(mask.any(axis=1)).max() + 1) if mask.any() else 0,
            spatial_score=res["image_score"],
            tiles=len(tiles),
            payload_tiles=int(sum(has_payload)),
            highest_score_tile_has_payload=has_payload[best],
            highest_attention_tile_has_payload=has_payload[peak_tile],
            pointing_strict=bool(mask[y, x]),
            pointing_16px=bool(dilate(mask, TOLERANCE_PX)[y, x]),
            heatmap_auc=roc_auc(heat, mask),
            prior_top_rows_auc=roc_auc(prior, mask),
            mass_in_mask=round(float((heat * mask).sum() / heat.sum()), 4) if heat.sum() > 0 else None,
            mask_area=round(float(mask.mean()), 5),
            status=res["status"],
        )
        per_image.append(rec)
        if n % 20 == 0:
            print(f"pairs {n}/{len(pairs)}", flush=True)
    return per_image


def summarise(per_image):
    def agg(recs):
        recs = [r for r in recs if "excluded" not in r]
        if not recs:
            return {"n": 0}
        mean = lambda key: round(float(np.mean([r[key] for r in recs if r[key] is not None])), 4)
        return {
            "n": len(recs),
            "mean_changed_pixels": round(float(np.mean([r["changed_pixels"] for r in recs])), 1),
            "mean_payload_rows": round(float(np.mean([r["payload_rows"] for r in recs])), 1),
            "mean_spatial_score": mean("spatial_score"),
            "highest_score_tile_hit_rate": mean("highest_score_tile_has_payload"),
            "highest_attention_tile_hit_rate": mean("highest_attention_tile_has_payload"),
            "random_tile_hit_rate": round(float(np.mean([r["payload_tiles"] / r["tiles"] for r in recs])), 4),
            "pointing_strict": mean("pointing_strict"),
            "pointing_16px": mean("pointing_16px"),
            "heatmap_pixel_auc": mean("heatmap_auc"),
            "prior_top_rows_pixel_auc": mean("prior_top_rows_auc"),
            "mass_in_mask": mean("mass_in_mask"),
            "uniform_mass_in_mask": mean("mask_area"),
            "empty_maps": sum(r["status"] == "empty" for r in recs),
        }
    out = {"all": agg(per_image)}
    for family in FAMILIES:
        out[family] = agg([r for r in per_image if r["family"] == family])
    out["excluded"] = sum("excluded" in r for r in per_image)
    return out


def write_markdown(path, meta, overhead, summary):
    lines = [
        "# Region localization: CPU overhead and dataset-specific mask comparison",
        "",
        f"Generated {meta['generated_utc']} by `tools/evaluate_localization.py`.",
        f"Model: {meta['model']} (`{meta['checkpoint']}`), Grad-CAM at `{meta['target_layer']}`, "
        f"{meta['tile_size']} px tiles. CPU: {meta['cpu']}, torch {meta['torch']} with "
        f"{meta['torch_threads']} threads.",
        "",
        "## CPU overhead (median of %d runs, synthetic noise images)" % meta["repeats"],
        "",
    ]
    keys = list(overhead[0].keys()) if overhead else []
    lines.append("| " + " | ".join(keys) + " |")
    lines.append("|" + "---|" * len(keys))
    for row in overhead:
        lines.append("| " + " | ".join(str(row[k]) for k in keys) + " |")
    lines += [
        "",
        "## Comparison with ground-truth change masks (held-out test pairs)",
        "",
        "Mask = pixels whose bit 0 differs between cover and stego (any RGB channel). "
        "**This measures this dataset's sequential embedding from pixel (0,0) only**; it is "
        "not a general localization accuracy. The `top rows` prior knows the embedding order "
        "and is the bar any honest claim would have to clear.",
        "",
        f"Manifest `{meta['manifest']}`, {meta['per_family']} stego images per family, seed "
        f"{meta['seed']}. Excluded pairs: {summary['excluded']}.",
        "",
        "| family | n | changed px | payload rows | spatial score | top-score tile hit | "
        "top-attention tile hit | random tile | pointing (strict / 16 px) | heatmap AUC | "
        "top-rows prior AUC | heat mass in mask | uniform |",
        "|" + "---|" * 13,
    ]
    for family in ("all",) + FAMILIES:
        s = summary[family]
        if not s.get("n"):
            continue
        lines.append(
            f"| {family} | {s['n']} | {s['mean_changed_pixels']} | {s['mean_payload_rows']} | "
            f"{s['mean_spatial_score']} | {s['highest_score_tile_hit_rate']} | "
            f"{s['highest_attention_tile_hit_rate']} | {s['random_tile_hit_rate']} | "
            f"{s['pointing_strict']} / {s['pointing_16px']} | {s['heatmap_pixel_auc']} | "
            f"{s['prior_top_rows_pixel_auc']} | {s['mass_in_mask']} | {s['uniform_mass_in_mask']} |")
    lines += [
        "",
        "Columns: *hit* = the chosen tile contains at least one changed pixel; *random tile* "
        "= expected hit rate of a uniformly random tile; *pointing* = the heatmap's maximum "
        "pixel is a changed pixel (strict) or within 16 px of one; *AUC* = pixel-level ROC "
        "AUC of the map against the mask; *heat mass in mask* = share of heatmap mass on "
        "changed pixels, vs. the mask's area share (*uniform*).",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="data/processed/manifest_test.csv")
    ap.add_argument("--per-family", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sizes", default="256,512,1024,2048")
    ap.add_argument("--batch-sizes", default="1,4,8")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--skip-overhead", action="store_true")
    ap.add_argument("--out", default="reports/localization")
    args = ap.parse_args()

    detector = EnsembleDetector()
    model, device, trained = load_spatial_model(detector.spatial_model_path, device=torch.device("cpu"))
    if not trained:
        sys.exit("No trained spatial checkpoint; nothing meaningful to measure.")
    out_dir = os.path.join(PROJECT_ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)

    overhead = [] if args.skip_overhead else measure_overhead(
        detector, model, device, [int(s) for s in args.sizes.split(",")],
        [int(b) for b in args.batch_sizes.split(",")], args.repeats)
    pairs = sample_pairs(os.path.join(PROJECT_ROOT, args.manifest), args.per_family, args.seed)
    per_image = evaluate_pairs(model, device, pairs)
    summary = summarise(per_image)

    meta = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": type(model).__name__, "checkpoint": detector.spatial_model_path,
        "target_layer": "layer11", "tile_size": int(getattr(model, "img_size", 256)),
        "cpu": platform.processor() or platform.machine(), "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(), "repeats": args.repeats,
        "manifest": args.manifest, "per_family": args.per_family, "seed": args.seed,
        "scope": "dataset-specific (sequential LSB embedding from pixel (0,0)); not a general accuracy",
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "overhead": overhead, "mask_comparison": summary}, f, indent=2)
    with open(os.path.join(out_dir, "per_image.csv"), "w", newline="", encoding="utf-8") as f:
        fields = sorted({k for r in per_image for k in r})
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_image)
    write_markdown(os.path.join(out_dir, "summary.md"), meta, overhead, summary)
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()
