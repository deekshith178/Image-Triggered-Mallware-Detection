"""
StegoLocator: a small U-Net that predicts, per pixel, whether the pixel carries embedded
payload bits (the "embedding region").

Input: 6 channels = RGB / 255 plus the three LSB planes (x mod 2). The LSB planes are given
explicitly because LSB embedding lives entirely in them; a network would otherwise have to
learn to isolate one-level differences from image content. Output: one logit per pixel.

Trained in Colab (StegoShield_Colab_Models.ipynb, which embeds this file verbatim) with
ground-truth masks from app.spatial_dl.synth. Evaluated against true masks (IoU, pixel
recall/precision), not judged by eye.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOCATOR_IN_CHANNELS = 6


def locator_input(rgb: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 -> (1, 6, H, W) float tensor: RGB/255 and LSB planes."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected an (H, W, 3) uint8 array")
    x = np.concatenate([rgb.astype(np.float32) / 255.0, (rgb & 1).astype(np.float32)], axis=2)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None]


class _Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.body(x)


class StegoLocator(nn.Module):
    """U-Net, 4 levels (16-32-64-128) with a 256-channel bottleneck; ~1.9M parameters."""

    def __init__(self, in_channels: int = LOCATOR_IN_CHANNELS, width: int = 16):
        super().__init__()
        self.in_channels = in_channels
        c = [width, width * 2, width * 4, width * 8, width * 16]
        self.enc = nn.ModuleList([_Block(in_channels, c[0]), _Block(c[0], c[1]),
                                  _Block(c[1], c[2]), _Block(c[2], c[3])])
        self.mid = _Block(c[3], c[4])
        self.up = nn.ModuleList([nn.ConvTranspose2d(c[i + 1], c[i], 2, stride=2) for i in range(3, -1, -1)])
        self.dec = nn.ModuleList([_Block(c[i] * 2, c[i]) for i in range(3, -1, -1)])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        skips = []
        for block in self.enc:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)


LOCATOR_CAVEAT = ("Experimental model output: pixels the locator predicts carry payload bits. "
                  "It is not proof of where data is hidden and does not recover the message.")
MAX_SINGLE_PASS_PIXELS = 1024 * 1024
_CACHE = {}


def load_locator(path: str):
    """Load a StegoLocator checkpoint with the restricted loader; cached by path and mtime."""
    import os
    from app.checkpoints import load_checkpoint
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in _CACHE:
        ck = load_checkpoint(path)
        model = StegoLocator(in_channels=int(ck.get("in_channels", LOCATOR_IN_CHANNELS)))
        model.load_state_dict(ck["model_state_dict"], strict=True)
        model.eval()
        meta = {k: ck.get(k) for k in ("epoch", "best_val_iou", "threshold", "selection_metric", "model_name")}
        _CACHE.clear()
        _CACHE[key] = (model, meta)
    return _CACHE[key]


@torch.no_grad()
def _single_pass(model: StegoLocator, rgb: np.ndarray, threshold: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    padded = np.pad(rgb, ((0, -h % 16), (0, -w % 16), (0, 0)), mode="edge")
    logits = model(locator_input(padded))[0, 0, :h, :w]
    return (torch.sigmoid(logits) > threshold).numpy()


def predict_mask(model: StegoLocator, rgb: np.ndarray, threshold: float = 0.5,
                 tile: int = 512) -> np.ndarray:
    """Boolean (H, W) region mask. Pads to a multiple of 16; large images go in tiles."""
    h, w = rgb.shape[:2]
    if h * w <= MAX_SINGLE_PASS_PIXELS:
        return _single_pass(model, rgb, threshold)
    mask = np.zeros((h, w), dtype=bool)
    for top in range(0, h, tile):
        for left in range(0, w, tile):
            part = rgb[top:top + tile, left:left + tile]
            mask[top:top + part.shape[0], left:left + part.shape[1]] = _single_pass(model, part, threshold)
    return mask


def mask_overlay_png(mask: np.ndarray) -> str:
    """Transparent RGBA PNG (data URL): predicted region in red at 60% opacity."""
    import base64
    import io
    from PIL import Image
    rgba = np.zeros(mask.shape + (4,), dtype=np.uint8)
    rgba[mask] = (220, 38, 38, 153)
    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def locate_payload(rgb: np.ndarray, path: str) -> dict:
    """Report-only locator output for one image."""
    model, meta = load_locator(path)
    threshold = float(meta.get("threshold") or 0.5)
    mask = predict_mask(model, rgb, threshold)
    rows, cols = np.nonzero(mask)
    bbox = None
    if rows.size:
        bbox = {"top": int(rows.min()), "left": int(cols.min()),
                "height": int(rows.max() - rows.min() + 1), "width": int(cols.max() - cols.min() + 1)}
    return {"model": "StegoLocator", "available": True, "role": "report-only; not part of the verdict",
            "checkpoint": meta, "threshold": threshold, "region_pixels": int(mask.sum()),
            "region_fraction": round(float(mask.mean()), 6), "bbox": bbox,
            "mask_png": mask_overlay_png(mask) if rows.size else None, "caveat": LOCATOR_CAVEAT}


def mask_metrics(pred: np.ndarray, truth: np.ndarray) -> dict:
    """IoU, precision and recall of boolean masks (NaN-free: empty unions give IoU 1)."""
    pred, truth = pred.astype(bool), truth.astype(bool)
    inter = int((pred & truth).sum())
    union = int((pred | truth).sum())
    return {"iou": 1.0 if union == 0 else inter / union,
            "precision": inter / int(pred.sum()) if pred.any() else (1.0 if not truth.any() else 0.0),
            "recall": inter / int(truth.sum()) if truth.any() else 1.0}
