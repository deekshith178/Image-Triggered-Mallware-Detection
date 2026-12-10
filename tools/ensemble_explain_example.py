"""
Reproducible example: component scores, ensemble output and Grad-CAM explanation for the
same images, plus a check of the heatmap against the pixels the embedder actually changed.

    .venv/Scripts/python tools/ensemble_explain_example.py
    .venv/Scripts/python tools/ensemble_explain_example.py --cover <clean.png> --stego <stego.png>

Writes to reports/ensemble_explain_example/ (override with --out):
    example.json             every number below, per image
    example.md               human-readable summary
    <name>_overlay_full.png  original image with the heatmap over the explained tile
    <name>_overlay_tile.png  the API's tile close-up overlay
    lsb_changes.png          pixels whose LSBs differ between cover and stego (white)

Deterministic on CPU: no sampling, model in eval mode. Uses whatever checkpoint is at
models/spatial_srnet.pt; with the current weak run1 checkpoint the deep branch is close
to constant, which this example makes visible rather than hiding.
"""

import argparse
import base64
import hashlib
import io
import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from app.ensemble import fusion  # noqa: E402
from app.ensemble.fusion import EnsembleDetector  # noqa: E402

DEFAULT_COVER = "dataset/test/test/clean/04001.png"
DEFAULT_STEGO = "dataset/test/test/stego/image_04001_html_0.png"


def _decode(data_url: str) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1]))))


def _full_overlay(rgb: np.ndarray, heat_rgba: np.ndarray, box: dict, opacity: float = 0.7):
    """Paste the transparent heatmap over `box` of the original image (what the dashboard draws)."""
    out = rgb.astype(np.float32).copy()
    h, w = box["height"], box["width"]
    heat = np.array(Image.fromarray(heat_rgba).resize((w, h), Image.Resampling.BILINEAR),
                    dtype=np.float32)
    a = heat[..., 3:4] / 255.0 * opacity
    region = out[box["top"]:box["top"] + h, box["left"]:box["left"] + w]
    region[:] = region * (1 - a) + heat[..., :3] * a
    # Dashed-free outline: 2px white border marks the explained tile.
    out[box["top"]:box["top"] + h, box["left"]:box["left"] + 2] = 255
    out[box["top"]:box["top"] + h, box["left"] + w - 2:box["left"] + w] = 255
    out[box["top"]:box["top"] + 2, box["left"]:box["left"] + w] = 255
    out[box["top"] + h - 2:box["top"] + h, box["left"]:box["left"] + w] = 255
    return out.clip(0, 255).astype(np.uint8)


def _heatmap_in_original(heat_rgba: np.ndarray, box: dict, shape) -> np.ndarray:
    """Heatmap values in original-image pixels; NaN outside the explained tile."""
    full = np.full(shape[:2], np.nan, dtype=np.float32)
    heat = np.array(Image.fromarray(heat_rgba[..., 3]).resize((box["width"], box["height"]),
                                                              Image.Resampling.BILINEAR),
                    dtype=np.float32) / 255.0
    full[box["top"]:box["top"] + box["height"], box["left"]:box["left"] + box["width"]] = heat
    return full


def _sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cover", default=DEFAULT_COVER)
    ap.add_argument("--stego", default=DEFAULT_STEGO)
    ap.add_argument("--out", default="reports/ensemble_explain_example")
    args = ap.parse_args(argv)

    out_dir = os.path.join(ROOT, args.out)
    os.makedirs(out_dir, exist_ok=True)
    fusion.EXPLAIN_DIR = out_dir  # keep the API's overlay PNGs next to this report

    paths = {"cover": os.path.join(ROOT, args.cover), "stego": os.path.join(ROOT, args.stego)}
    images = {k: np.array(Image.open(p).convert("RGB"), dtype=np.uint8) for k, p in paths.items()}
    if images["cover"].shape != images["stego"].shape:
        raise SystemExit("cover and stego must have the same size")

    # Ground truth for this pair: any pixel whose LSB differs in any channel.
    changed = ((images["cover"] ^ images["stego"]) & 1).any(axis=2)
    Image.fromarray((changed * 255).astype(np.uint8)).save(os.path.join(out_dir, "lsb_changes.png"))
    rows = np.nonzero(changed.any(axis=1))[0]

    detector = EnsembleDetector()
    report = {
        "checkpoint": detector.spatial_model_path,
        "lsb_changes": {
            "pixels_changed": int(changed.sum()),
            "fraction_changed": round(float(changed.mean()), 6),
            "rows_touched": [int(rows.min()), int(rows.max())] if rows.size else None,
        },
        "images": {},
    }

    for name, path in paths.items():
        res = detector.analyze(path, request_id=f"example_{name}")
        expl, spatial = res["explanation"], res["branch_results"]["spatial_dl"]
        entry = {
            "path": os.path.relpath(path, ROOT).replace("\\", "/"),
            "sha256": _sha256(path),
            "verdict": res["verdict"],
            "confidence": res["confidence"],
            "degraded": res["degraded"],
            "fusion_components": res["fusion"]["components"],
            "classical": res["branch_results"]["classical"],
            "spatial_dl": {k: spatial.get(k) for k in ("model", "score", "weights_loaded",
                                                       "tile_scores", "winning_tile_original")},
            "explanation": {k: expl.get(k) for k in ("status", "target_layer", "target",
                                                     "explained_score", "score_consistent",
                                                     "tile_original")},
            "warnings": res.get("warnings", []),
        }
        if expl.get("heatmap_b64") and expl.get("tile_original"):
            heat_rgba = _decode(expl["heatmap_b64"])
            box = expl["tile_original"]
            Image.fromarray(_full_overlay(images[name], heat_rgba, box)).save(
                os.path.join(out_dir, f"{name}_overlay_full.png"))
            # The detector already wrote its tile close-up as example_<name>.png; rename it.
            os.replace(os.path.join(out_dir, f"example_{name}.png"),
                       os.path.join(out_dir, f"{name}_overlay_tile.png"))

            full = _heatmap_in_original(heat_rgba, box, images[name].shape)
            inside = ~np.isnan(full)
            peak = np.unravel_index(np.nanargmax(full), full.shape)
            stats = {
                "peak_original_yx": [int(peak[0]), int(peak[1])],
                "peak_on_changed_pixel": bool(changed[peak]),
                "changed_pixels_inside_explained_tile": int((changed & inside).sum()),
            }
            if (changed & inside).any() and (~changed & inside).any():
                stats["mean_heat_on_changed"] = round(float(full[changed & inside].mean()), 4)
                stats["mean_heat_on_unchanged"] = round(float(full[~changed & inside].mean()), 4)
            entry["explanation"]["vs_lsb_changes"] = stats
        report["images"][name] = entry

    a, b = (report["images"][k]["spatial_dl"]["score"] for k in ("cover", "stego"))
    report["spatial_score_difference"] = round(float(b - a), 4) if a is not None and b is not None else None

    with open(os.path.join(out_dir, "example.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    lines = ["# Ensemble + Grad-CAM worked example", "",
             f"Generated by `tools/ensemble_explain_example.py`. Checkpoint: `{report['checkpoint']}`.", "",
             f"LSB changes between the pair: {report['lsb_changes']['pixels_changed']} pixels "
             f"({report['lsb_changes']['fraction_changed']:.2%}), rows {report['lsb_changes']['rows_touched']}.", "",
             "| | cover | stego |", "|---|---|---|"]
    ci, si = report["images"]["cover"], report["images"]["stego"]

    def comp(entry, branch):
        c = next(x for x in entry["fusion_components"] if x["branch"] == branch)
        return (f"{c['score']} x {c['weight']} = {c['contribution']}" if c["included"]
                else f"excluded ({c['reason']})")

    rows_md = [
        ("verdict / confidence", f"{ci['verdict']} / {ci['confidence']}", f"{si['verdict']} / {si['confidence']}"),
        ("classical vote (score x weight = contribution)", comp(ci, "classical"), comp(si, "classical")),
        ("RS estimate (channel)", f"{ci['classical'].get('estimated_payload')} ({ci['classical'].get('channel')})",
         f"{si['classical'].get('estimated_payload')} ({si['classical'].get('channel')})"),
        ("spatial score x weight = contribution", comp(ci, "spatial_dl"), comp(si, "spatial_dl")),
        ("spatial tile scores", ci["spatial_dl"]["tile_scores"], si["spatial_dl"]["tile_scores"]),
        ("explained tile (original px)", ci["explanation"]["tile_original"], si["explanation"]["tile_original"]),
        ("Grad-CAM status / layer", f"{ci['explanation']['status']} / {ci['explanation']['target_layer']}",
         f"{si['explanation']['status']} / {si['explanation']['target_layer']}"),
        ("explained score (consistent?)", f"{ci['explanation']['explained_score']} ({ci['explanation']['score_consistent']})",
         f"{si['explanation']['explained_score']} ({si['explanation']['score_consistent']})"),
        ("heatmap vs LSB changes", ci["explanation"].get("vs_lsb_changes"), si["explanation"].get("vs_lsb_changes")),
    ]
    lines += [f"| {k} | {c} | {s} |" for k, c, s in rows_md]
    lines += ["", "The heatmap explains the spatial model's response on the explained tile. It is "
              "not evidence of where data is hidden; compare it with `lsb_changes.png`."]
    with open(os.path.join(out_dir, "example.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(json.dumps({k: {"verdict": v["verdict"], "confidence": v["confidence"]}
                      for k, v in report["images"].items()}, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
