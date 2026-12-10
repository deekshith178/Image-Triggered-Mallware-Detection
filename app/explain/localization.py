"""
Experimental suspicious-region localization for the spatial model (SRNet / ZhuNet).

What this produces
------------------
For an uploaded image it runs Grad-CAM on **every** tile the spatial detector scores (the
same `spatial_windows` grid as `predict_spatial_dl`, so the per-tile scores are the scores
behind the image-level max), and pastes the maps back onto the original pixel grid:

* `tiles`   – each tile's box in original-image pixels and its model score. These are the
  model's own outputs and are the most meaningful part of the response.
* `heatmap` – one Grad-CAM map for the whole image. Each tile's map is kept **unnormalised**
  (the ReLU'd channel-weighted activations for the logit margin), overlapping tile areas
  take the maximum, and the result is divided by its maximum over the whole image. Colours
  are therefore comparable *between the tiles of this image* but not across images.

What it is not
--------------
It explains which regions raised the model's stego score. It does not recover a hidden
message and it does not prove where data is embedded: a weak model can attend to texture
or edges, and SRNet's attributed layer (layer11) has one cell per 16x16 pixel block, far
coarser than a single changed LSB. There is no localization accuracy claim here; see
docs/localization.md for the measured, dataset-specific comparison with ground-truth masks.

Image-level classification is unaffected: this module never produces a verdict.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image

from app.config import env_int
from app.explain.gradcam import (GradCAM, GradCAMUnsupported, heatmap_to_rgba, png_b64,
                                 resolve_gradcam_layer)
from app.spatial_dl.dataset import _nearest_source_index, tile_bounds_to_original
from app.spatial_dl.predict import (_to_tensor, near_uniform_flags, select_scored_tile,
                                     spatial_windows)

# A 2048x2048 image is 64 tiles of 256 px. Each tile costs a forward *and* a backward pass,
# so the default cap keeps the worst case to tens of seconds on CPU while holding the
# shared model lock. Configurable with STEGOSHIELD_LOCALIZE_MAX_TILES (1-1024).
MAX_LOCALIZATION_TILES = env_int("STEGOSHIELD_LOCALIZE_MAX_TILES", 64, 1, 1024)
# Windows per forward/backward pass. On CPU, batching was measured slower than one window
# at a time (docs/localization.md), so the default is 1; larger batches may help on a GPU.
BATCH_SIZE = 1
# The returned heatmap PNG is downscaled to this longest side; the dashboard stretches it
# over the whole image, so only the transfer size changes, not the mapping.
MAX_HEATMAP_SIDE = 1024

LOCALIZATION_CAVEAT = (
    "Experimental. The map shows which regions raised the spatial model's stego score. It is "
    "not a map of hidden data, it cannot recover a message, and it does not prove where data "
    "is embedded. Colours are normalised over this image only, so they are not comparable "
    "across images. The image-level result above is unchanged by this view."
)
EVALUATION_NOTE = (
    "Qualitative only in the service: no localization accuracy is claimed. The one measured "
    "comparison with ground-truth masks applies to this project's dataset, whose embedder "
    "writes sequentially from pixel (0,0); see docs/localization.md."
)
METHOD = ("Grad-CAM (logit margin) on every scoring tile; unnormalised tile maps pasted onto "
          "the original pixel grid, maximum where tiles overlap, divided by the image maximum")


class LocalizationUnavailable(RuntimeError):
    """Localization cannot be produced; `status_code` and `detail` say why."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _resize_float(arr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear resize of a float map. Safe for heatmaps, which carry no LSB plane."""
    if arr.shape == (height, width):
        return arr.astype(np.float32, copy=False)
    img = Image.fromarray(np.ascontiguousarray(arr, dtype=np.float32))  # mode "F"
    return np.asarray(img.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)


def expanded_to_original(canvas: np.ndarray, height: int, width: int) -> np.ndarray:
    """
    Map a map defined on the nearest-neighbour-enlarged grid back to the original grid.

    `tile_windows_np` enlarges an undersized image with PIL NEAREST before tiling. Each
    enlarged position reads exactly one original pixel (`_nearest_source_index`), so every
    original pixel takes the maximum over the enlarged positions that copied it. This is an
    exact inverse of the duplication, not a resampling.
    """
    exp_h, exp_w = canvas.shape
    if (exp_h, exp_w) == (height, width):
        return canvas
    rows = _nearest_source_index(height, exp_h)
    cols = _nearest_source_index(width, exp_w)
    by_row = np.zeros((height, exp_w), dtype=np.float32)
    np.maximum.at(by_row, rows, canvas)
    out = np.zeros((width, height), dtype=np.float32)
    np.maximum.at(out, cols, by_row.T)
    return out.T


def localize_regions(model: torch.nn.Module, rgb_np: np.ndarray, device=None,
                     max_tiles: int = None, batch_size: int = BATCH_SIZE) -> dict:
    """
    Per-tile scores plus a whole-image Grad-CAM map for `rgb_np` (H, W, 3) uint8.

    Raises LocalizationUnavailable(422) for an unsupported architecture or too many tiles.
    The caller is responsible for refusing untrained weights (503) before calling this.

    Returns a dict with `heatmap` (float32 (H, W) in [0, 1], original pixel grid) and
    JSON-ready metadata; `localization_response` turns it into the API body.
    """
    started = time.perf_counter()
    if rgb_np.ndim != 3 or rgb_np.shape[2] != 3 or rgb_np.dtype != np.uint8:
        raise ValueError(f"expected an (H, W, 3) uint8 array, got {rgb_np.shape} {rgb_np.dtype}")
    height, width = int(rgb_np.shape[0]), int(rgb_np.shape[1])
    max_tiles = MAX_LOCALIZATION_TILES if max_tiles is None else int(max_tiles)
    try:
        layer_name, target_layer = resolve_gradcam_layer(model)
    except GradCAMUnsupported as e:
        raise LocalizationUnavailable(422, f"Localization is not supported for this model: {e}")

    size = int(getattr(model, "img_size", 256))
    in_channels = int(getattr(model, "in_channels", 3))
    windows = spatial_windows(rgb_np, size, tiled=True)
    if len(windows) > max_tiles:
        raise LocalizationUnavailable(422, (
            f"The image is {width}x{height}, which needs {len(windows)} model tiles of "
            f"{size}x{size}; localization is limited to {max_tiles} tiles. The image-level "
            "analysis is not affected by this limit."))

    if device is None:
        try:
            device = next(model.parameters()).device
        except (StopIteration, AttributeError):
            device = torch.device("cpu")

    gradcam = GradCAM(model, target_layer)
    tile_maps, scores = [], []
    for start in range(0, len(windows), max(1, int(batch_size))):
        chunk = windows[start:start + batch_size]
        crops = [w for w, _ in chunk]
        if in_channels == 1:
            crops = [np.array(Image.fromarray(c).convert("L"), dtype=np.uint8) for c in crops]
        batch = torch.cat([_to_tensor(c) for c in crops]).to(device)
        try:
            cams, logits = gradcam.raw_cams(batch, target="logit_margin")
        except GradCAMUnsupported as e:
            raise LocalizationUnavailable(422, f"Localization is not supported for this model: {e}")
        probs = torch.softmax(logits.float(), dim=1)[:, 1].numpy()
        if not np.all(np.isfinite(probs)):
            raise ValueError("spatial model produced a non-finite score")
        scores.extend(float(p) for p in probs)
        tile_maps.extend(_resize_float(cam, size, size) for cam in cams)
    gradcam_ms = (time.perf_counter() - started) * 1000

    # Paste onto the grid the tiles were cut from (the original image, or its NEAREST
    # enlargement when a side is smaller than one tile), then map back to original pixels.
    space = windows[0][1]["coordinate_space"]
    canvas = np.zeros((max(height, size), max(width, size)), dtype=np.float32)
    for (_, b), tmap in zip(windows, tile_maps):
        region = canvas[b["top"]:b["top"] + size, b["left"]:b["left"] + size]
        np.maximum(region, tmap, out=region)
    raw = expanded_to_original(canvas, height, width)
    raw_max = float(raw.max()) if raw.size else 0.0
    heatmap = raw / raw_max if raw_max > 0 else np.zeros_like(raw)

    tops = sorted({b["top"] for _, b in windows})
    lefts = sorted({b["left"] for _, b in windows})
    # Same image-level tile as predict_spatial_dl: near-uniform tiles cannot win the max.
    # If every tile is near-uniform there is no image-level tile (None).
    excluded, fractions = near_uniform_flags(windows)
    winning = select_scored_tile(scores, excluded)
    tiles = []
    for i, ((_, b), tmap, s) in enumerate(zip(windows, tile_maps, scores)):
        peak = float(tmap.max()) if tmap.size else 0.0
        tiles.append({
            "index": i,
            "row": tops.index(b["top"]),
            "col": lefts.index(b["left"]),
            "box": tile_bounds_to_original(b, height, width),
            "box_scored": dict(b),
            "score": round(s, 4),
            # Peak attention of this tile relative to the image maximum (same scale as the
            # heatmap colours); 0 means no region of the tile raised the score.
            "relative_peak": round(peak / raw_max, 4) if raw_max > 0 else 0.0,
            "is_highest_score": i == winning,
            "near_uniform": excluded[i],
            "dominant_fraction": round(fractions[i], 4),
        })

    return {
        "heatmap": heatmap,
        "raw_max": raw_max,
        "status": "generated" if raw_max > 0 else "empty",
        "model": "ZhuNet" if type(model).__name__ == "ZhuNet" else "SRNet",
        "target_layer": layer_name,
        "target": "logit_margin",
        "tile_size": size,
        "tiles": tiles,
        "grid": {"rows": len(tops), "cols": len(lefts)},
        "highest_score_tile_index": winning,
        "image_score": round(scores[winning], 4) if winning is not None else None,
        "image_size": {"height": height, "width": width},
        "coordinate_space": space,
        "timing_ms": {"gradcam": round(gradcam_ms, 1),
                      "total": round((time.perf_counter() - started) * 1000, 1)},
    }


def localization_response(result: dict, is_jpeg: bool = False) -> dict:
    """JSON body for POST /localize, built from `localize_regions` output."""
    heatmap = result["heatmap"]
    height, width = heatmap.shape
    scale = min(1.0, MAX_HEATMAP_SIDE / max(height, width))
    out_w, out_h = max(1, round(width * scale)), max(1, round(height * scale))
    small = _resize_float(heatmap, out_w, out_h) if scale < 1.0 else heatmap

    notes = []
    if result["coordinate_space"] == "nearest_expanded":
        notes.append(f"The image is smaller than one {result['tile_size']}x{result['tile_size']} "
                     "model tile in at least one dimension, so it was enlarged with "
                     "nearest-neighbour for scoring (as in the analysis). Boxes and the "
                     "heatmap are mapped back exactly to the original pixels.")
    if len(result["tiles"]) == 1:
        notes.append("Only one tile was scored, so per-tile scores cannot be compared.")
    if result["status"] == "empty":
        notes.append("The map is empty: no region of any tile raised the model's stego score "
                     "at the attributed layer.")
    skipped = sum(1 for t in result["tiles"] if t.get("near_uniform"))
    if skipped:
        notes.append(f"{skipped} near-uniform tile(s) (>= 95% one colour) are shown but do not "
                     "count for the highest score, as in the analysis: the model scores their "
                     "flat background, not payload evidence."
                     + (" No tile is left, so there is no highest-scoring tile."
                        if result["highest_score_tile_index"] is None else ""))
    if is_jpeg:
        notes.append("JPEG input: the spatial model was trained on lossless PNG LSB embedding "
                     "and sees decoded pixels here; the JPEG/DCT branch has no localization.")

    return {
        "experimental": True,
        "purpose": ("Show which image regions contributed most to the spatial model's score. "
                    "Separate from the image-level verdict, which this endpoint does not "
                    "produce or change."),
        "status": result["status"],
        "method": METHOD,
        "model": result["model"],
        "target_layer": result["target_layer"],
        "target": result["target"],
        "tile_size": result["tile_size"],
        "image_size": result["image_size"],
        "coordinate_space": "original",
        "scored_on": result["coordinate_space"],
        "grid": result["grid"],
        "tiles": result["tiles"],
        "highest_score_tile_index": result["highest_score_tile_index"],
        "spatial_score": result["image_score"],
        "score_kind": ("uncalibrated softmax P(stego) per tile; the spatial branch's score is "
                       "the maximum over these tiles"),
        "heatmap_b64": "data:image/png;base64," + png_b64(heatmap_to_rgba(small)),
        "heatmap_size": {"height": int(out_h), "width": int(out_w)},
        "heatmap_covers": "the whole original image (stretch it over the image to overlay)",
        "colormap": "jet",
        "legend": {"low": "no contribution (transparent)",
                   "high": "strongest contribution within this image"},
        "timing_ms": result["timing_ms"],
        "notes": notes,
        "caveat": LOCALIZATION_CAVEAT,
        "evaluation": EVALUATION_NOTE,
    }
