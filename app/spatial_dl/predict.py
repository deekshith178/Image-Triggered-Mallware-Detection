"""
Inference Module for Spatial Deep Learning Steganalysis (SRNet)

Loads trained model weights and evaluates stego probability for single input images.

If the checkpoint is missing, this module still returns a result so the API stays up, but
it reports `weights_loaded: False` and refuses to present the output as a real detection.
An untrained network produces confident-looking noise; silently passing that off as a
verdict is worse than returning nothing.
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from app.checkpoints import load_checkpoint
from app.spatial_dl.model import SRNet, ZhuNet
from app.spatial_dl.dataset import crop_np, tile_bounds_to_original, tile_windows_np

DEFAULT_MODEL_PATH = "models/spatial_srnet.pt"
DEFAULT_IMG_SIZE = 256
DEFAULT_CROP_MODE = 'topleft'

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Global model cache to avoid re-loading weights on every request.
_MODEL_CACHE = {}


def _resolve(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


def _build(arch: str, in_channels: int, device):
    cls = ZhuNet if arch.lower() == 'zhunet' else SRNet
    return cls(num_classes=2, in_channels=in_channels).to(device)


def load_spatial_model(model_path: str = DEFAULT_MODEL_PATH, device: torch.device = None,
                       require_weights: bool = False):
    """
    Load the trained PyTorch spatial model from a checkpoint.

    Returns (model, device, weights_loaded). `weights_loaded` is False when no checkpoint
    was found and an untrained architecture was instantiated instead — callers must
    propagate that fact rather than treat the scores as meaningful.

    Set require_weights=True (evaluation, benchmarking) to raise instead of falling back.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved = _resolve(model_path)
    cache_key = (resolved, str(device))
    cached = _MODEL_CACHE.get(cache_key)
    if cached is not None:
        # The cache is checked before the filesystem, so it must honour require_weights too.
        # Otherwise an untrained model cached by an earlier predict_spatial_dl() call is
        # handed back to an evaluation path that explicitly asked to fail loudly — the guard
        # would look enforced while being bypassed by call order alone.
        if require_weights and not cached[2]:
            raise FileNotFoundError(
                f"No trained spatial model at '{resolved}' (an untrained network was already "
                f"instantiated earlier in this process). Train one first:\n"
                f"  python -m app.spatial_dl.train"
            )
        return cached

    if not os.path.isfile(resolved):
        if require_weights:
            raise FileNotFoundError(
                f"No trained spatial model at '{resolved}'. Train one first:\n"
                f"  python -m app.spatial_dl.train\n"
                f"Evaluating an untrained network would produce meaningless metrics."
            )
        print(f"WARNING: no checkpoint at '{resolved}'. Using an UNTRAINED network — "
              f"scores are not valid detections.", flush=True)
        model = _build('srnet', 3, device)
        model.img_size = DEFAULT_IMG_SIZE
        model.crop_mode = DEFAULT_CROP_MODE
        model.eval()
        result = (model, device, False)
        _MODEL_CACHE[cache_key] = result
        return result

    checkpoint = load_checkpoint(resolved, map_location=device)
    arch = checkpoint.get('arch', 'srnet')
    in_channels = checkpoint.get('in_channels', 3)

    model = _build(arch, in_channels, device)
    model.load_state_dict(checkpoint['model_state_dict'])
    # Stash the training crop size and window on the model so callers preprocess
    # identically without having to re-open the checkpoint themselves. A checkpoint
    # trained on a top-left crop and evaluated on a centre crop would score at chance on
    # most of this dataset's positives, and nothing in the numbers would say why.
    model.img_size = checkpoint.get('img_size', DEFAULT_IMG_SIZE)
    model.crop_mode = checkpoint.get('crop_mode', DEFAULT_CROP_MODE)
    model.eval()

    result = (model, device, True)
    _MODEL_CACHE[cache_key] = result
    return result


def load_image_np(image_input, in_channels: int = 3) -> np.ndarray:
    """Turn a path / PIL image / numpy array into a uint8 array in the model's colour mode."""
    mode = 'RGB' if in_channels == 3 else 'L'

    if isinstance(image_input, str):
        return np.array(Image.open(image_input).convert(mode), dtype=np.uint8)
    if isinstance(image_input, Image.Image):
        return np.array(image_input.convert(mode), dtype=np.uint8)
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.dtype != np.uint8:
            # Accept float arrays in [0, 1] as well as raw uint8.
            arr = (arr * 255.0).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
        return np.array(Image.fromarray(arr).convert(mode), dtype=np.uint8)

    raise TypeError(f"Unsupported image_input type: {type(image_input)}")


def _to_tensor(img_np: np.ndarray) -> torch.Tensor:
    """(H, W) -> (1, 1, H, W);  (H, W, 3) -> (1, 3, H, W), scaled to [0, 1]."""
    arr = np.ascontiguousarray(img_np, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def preprocess_spatial(image_input, in_channels: int = 3, img_size: int = DEFAULT_IMG_SIZE,
                       crop_mode: str = DEFAULT_CROP_MODE):
    """
    Turn a path / PIL image / numpy array into a (1, C, img_size, img_size) float tensor.

    Crops rather than resizing, matching the training transform in
    app/spatial_dl/dataset.py.
    """
    img_np = load_image_np(image_input, in_channels=in_channels)
    return _to_tensor(crop_np(img_np, img_size, mode=crop_mode))


def spatial_windows(img_np: np.ndarray, img_size: int, tiled: bool = True,
                    crop_mode: str = DEFAULT_CROP_MODE):
    """
    The exact (window, bounds) list the spatial detector scores.

    Shared by `predict_spatial_dl` and the Grad-CAM path in app/ensemble/fusion.py so the
    explained window is, by construction, the window that produced the reported score.
    Single-crop bounds are None (unchanged contract).
    """
    if tiled:
        return tile_windows_np(img_np, img_size)
    return [(crop_np(img_np, img_size, mode=crop_mode), None)]


# A tile is "near-uniform" when at least this fraction of its pixels share one exact colour
# (all channels). Chosen on validation data only (reports/near_uniform_tiles/summary.md):
# the smallest grid value at which no validation stego tile above it scores more than an
# all-black tile does (SRNet run2: 0.818 for any such tile, clean or stego, AUC 0.47), while
# tiles at 90-95% still carry evidence (stego up to 0.988). Upscaling these icons by any
# method turns their transparent-black corners into such tiles.
NEAR_UNIFORM_MIN_FRACTION = 0.95


def dominant_colour_fraction(window: np.ndarray) -> float:
    """Fraction of the window's pixels equal to its most common exact colour (all channels)."""
    arr = np.asarray(window)
    if arr.ndim == 2:
        flat = arr.reshape(-1).astype(np.uint32)
    else:
        px = arr.reshape(-1, arr.shape[-1]).astype(np.uint32)
        flat = np.zeros(px.shape[0], np.uint32)
        for c in range(px.shape[1]):
            flat = (flat << 8) | px[:, c]
    if flat.size == 0:
        return 0.0
    _, counts = np.unique(flat, return_counts=True)
    return float(counts.max()) / flat.size


_DEFAULT = object()  # resolve NEAR_UNIFORM_MIN_FRACTION at call time (tests may override it)


def near_uniform_flags(windows_with_bounds, min_fraction=_DEFAULT):
    """
    (flags, fractions): flag = the window's dominant-colour fraction is >= `min_fraction`.

    SRNet scores such a window by its flat background, not by payload evidence: an all-black
    256 px tile scores 0.818 with run2, and the same tile with a sequential LSB payload of up
    to 256 bytes still scores 0.818. Small payloads in flat areas are covered by the
    payload-structure check instead. `min_fraction=None` flags nothing.
    """
    if min_fraction is _DEFAULT:
        min_fraction = NEAR_UNIFORM_MIN_FRACTION
    fractions = [dominant_colour_fraction(w) for w, _ in windows_with_bounds]
    if min_fraction is None:
        return [False] * len(fractions), fractions
    return [f >= min_fraction for f in fractions], fractions


def select_scored_tile(scores, excluded):
    """First index of the highest score among tiles not excluded; None if all are excluded."""
    candidates = [i for i, ex in enumerate(excluded) if not ex]
    if not candidates:
        return None
    return max(candidates, key=lambda i: scores[i])


ALL_TILES_UNIFORM_REASON = (
    "every model tile is near-uniform (>= {pct:g}% of its pixels one colour); SRNet scores such "
    "tiles by their flat background, not by payload evidence, so the spatial branch gives no "
    "score for this image")


def predict_spatial_dl(image_input, model_path: str = DEFAULT_MODEL_PATH,
                       img_size: int = None, threshold: float = 0.5,
                       tiled: bool = True,
                       near_uniform_min_fraction=_DEFAULT) -> dict:
    """
    Run spatial deep learning steganography detection on an input image.

    `img_size` defaults to the crop size recorded in the checkpoint, so inference matches
    training without the caller having to know it.

    With `tiled=True` (the default) the image is covered by a grid of `img_size` tiles and
    the image-level score is the **maximum** tile score. The detector is trained on a single
    fixed window, so scoring only that window would make the verdict depend on where the
    payload happens to sit; tiling removes that dependence and is what makes the reported
    metrics a claim about detection rather than about this dataset's embedding offset. The
    cost is a higher false-positive rate — a clean image gets several independent chances to
    trip the threshold — which is why `tiles_scored` is returned alongside the score.

    Near-uniform tiles (`near_uniform_flags`, dominant colour >= `near_uniform_min_fraction`
    of the pixels) are scored and reported but cannot provide the image-level score; the max
    is taken over the other tiles. If every tile is near-uniform, `score` is None and
    `excluded_reason` says why: the spatial branch has no evidence for this image. The
    decision policy's thresholds were fitted on scores aggregated this way
    (docs/decision_policy.md §8). `near_uniform_min_fraction=None` restores the plain max.

    Returns:
        {
            "model": "SRNet",
            "score": float | None,    # P(stego), max over scored tiles; None if all skipped
            "flagged": bool,          # score > threshold (False when score is None)
            "weights_loaded": bool,   # False => score is noise from an untrained net
            "tiles_scored": int,
            "crop_mode": str,
            "winning_tile_index": int | None,  # first argmax; None for single crop
            "winning_tile": dict | None,       # bounds with explicit coordinate space
            "winning_tile_original": dict | None,  # same tile in original-image pixels
            "tile_scores": list[float],        # every tile's P(stego), tile order
            "skipped_tiles": list[dict],       # near-uniform tiles kept out of the max:
                                               # {index, dominant_fraction, reason}
            "near_uniform_min_fraction": float | None,
            "excluded_reason": str | None,     # set when every tile was skipped
            "aggregation": str,                # how `score` was taken from the tiles
            "image_size": {"height": int, "width": int},
        }

    Score meaning: softmax P(stego) of the most suspicious window, in [0, 1]. It is an
    uncalibrated network output (and a max over several windows), not a posterior
    probability, and it is not on the same scale as the classical branch's vote.
    """
    model, device, weights_loaded = load_spatial_model(model_path)
    in_channels = getattr(model, 'in_channels', 3)
    crop_mode = getattr(model, 'crop_mode', DEFAULT_CROP_MODE)
    if img_size is None:
        img_size = getattr(model, 'img_size', DEFAULT_IMG_SIZE)

    img_np = load_image_np(image_input, in_channels=in_channels)
    windows_with_bounds = spatial_windows(img_np, img_size, tiled=tiled, crop_mode=crop_mode)

    scores = []
    with torch.no_grad():
        for window, _ in windows_with_bounds:
            logits = model(_to_tensor(window).to(device))
            probs = F.softmax(logits, dim=1)
            scores.append(float(probs[0, 1].item()))

    if not all(np.isfinite(scores)):
        # NaN would make argmax pick an arbitrary tile and poison any downstream average;
        # fail loudly so the ensemble can exclude the branch instead.
        raise ValueError("spatial model produced a non-finite score")

    if near_uniform_min_fraction is _DEFAULT:
        near_uniform_min_fraction = NEAR_UNIFORM_MIN_FRACTION
    if tiled:
        excluded, fractions = near_uniform_flags(windows_with_bounds, near_uniform_min_fraction)
    else:
        excluded, fractions = [False] * len(scores), [None] * len(scores)
    winning_index = select_scored_tile(scores, excluded)
    skipped = [{"index": i, "dominant_fraction": round(fractions[i], 4),
                "reason": "near_uniform"} for i, ex in enumerate(excluded) if ex]
    aggregation = ("single crop" if not tiled else
                   "max over tiles" if near_uniform_min_fraction is None else
                   "max over non-uniform tiles")
    common = {
        "model": "ZhuNet" if isinstance(model, ZhuNet) else "SRNet",
        "weights_loaded": weights_loaded,
        "tiles_scored": len(scores),
        "crop_mode": crop_mode if not tiled else f"tiled_{img_size}",
        "tile_scores": [round(s, 4) for s in scores],
        "skipped_tiles": skipped,
        "near_uniform_min_fraction": near_uniform_min_fraction if tiled else None,
        "aggregation": aggregation,
        "image_size": {"height": int(img_np.shape[0]), "width": int(img_np.shape[1])},
    }
    if winning_index is None:
        return {**common, "score": None, "flagged": False, "winning_tile_index": None,
                "winning_tile": None, "winning_tile_original": None,
                "excluded_reason": ALL_TILES_UNIFORM_REASON.format(
                    pct=100 * near_uniform_min_fraction)}
    score = scores[winning_index]

    # The score is reported as the calibrated posterior it is. The previous version
    # multiplied sub-threshold scores by 0.25, which made "score" disagree with
    # "flagged" and silently distorted the ensemble weighting downstream.
    #
    # Threshold the *rounded* value, so `flagged` is always exactly `score > threshold` for
    # the score actually reported. Thresholding the raw float instead lets the two disagree
    # at the boundary (0.50001 rounds to 0.5 but compares as greater).
    reported = round(score, 4)

    return {
        **common,
        "score": reported,
        "flagged": bool(reported > threshold),
        "winning_tile_index": winning_index if tiled else None,
        "winning_tile": windows_with_bounds[winning_index][1],
        "winning_tile_original": tile_bounds_to_original(
            windows_with_bounds[winning_index][1], img_np.shape[0], img_np.shape[1]),
        "excluded_reason": None,
    }
