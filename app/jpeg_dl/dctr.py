"""
DCTR features (Holub & Fridrich, "Low-complexity features for JPEG steganalysis using
undecimated DCT", IEEE TIFS 2015) for JPEG images, computed with numpy only.

Definition used here:

* Input: the decoded luma channel Y of the JPEG (libjpeg's YCbCr output, no colour
  conversion and no RGB round trip) and the JPEG quality factor QF.
* 64 kernels B(k,l), the 8 x 8 orthonormal DCT basis. U(k,l) = Y correlated with B(k,l)
  ("valid" region, every pixel offset: an undecimated DCT). The sign/flip difference to a
  convolution does not matter because only |U| is used.
* Quantisation: R = min(T, round(|U| / q)) with T = 4 and q = 8 * (2 - QF / 50) (the paper's
  step for 50 <= QF < 100; QF below 50 uses q = 8 and q is at least 0.5).
* For each kernel, the outputs are split by their position modulo 8 relative to the JPEG
  grid, and the 64 phases are merged into 25 symmetric classes (phase a and 8 - a on each
  axis). Each class gets a 5-bin histogram of R normalised to sum to 1.
* Feature order: kernel (k, l) row-major, then class (a, b) row-major, then bin 0..T.
  64 x 25 x 5 = 8,000 values.

Large images are reduced to a centred crop of at most ``max_side`` x ``max_side`` pixels
whose corner lies on the 8 x 8 grid, so phases stay aligned (``crop`` in the result). The
same crop rule applies during training and in the API.

Not verified against the authors' MATLAB reference (none is available here); the unit tests
check the defining properties.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image

T = 4
N_KERNELS = 64
N_CLASSES = 25
FEATURE_DIM = N_KERNELS * N_CLASSES * (T + 1)
DEFAULT_MAX_SIDE = 1024

# Standard IJG luminance table (quality 50), natural order.
_IJG_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)

_FOLD = np.array([0, 1, 2, 3, 4, 3, 2, 1])  # phase a and 8 - a share a class


def _basis_1d() -> np.ndarray:
    """c[k, m] = w_k / 2 * cos(pi * k * (2m + 1) / 16); outer(c[k], c[l]) is B(k,l)."""
    k = np.arange(8)[:, None]
    m = np.arange(8)[None, :]
    w = np.where(k == 0, 1 / np.sqrt(2), 1.0)
    return (w / 2 * np.cos(np.pi * k * (2 * m + 1) / 16)).astype(np.float32)


C = _basis_1d()


def ijg_table(quality: int) -> np.ndarray:
    scale = 5000 / quality if quality < 50 else 200 - 2 * quality
    return np.clip(np.floor((_IJG_LUMA * scale + 50) / 100), 1, 255)


def estimate_quality(luma_table) -> Tuple[int, bool]:
    """IJG quality whose luma table matches best; (quality, exact match). Order-agnostic."""
    table = np.sort(np.asarray(luma_table, dtype=np.float64).reshape(-1))
    if table.size != 64:
        raise ValueError(f"expected a 64-entry quantisation table, got {table.size}")
    errors = [np.abs(np.sort(ijg_table(q)) - table).sum() for q in range(1, 101)]
    best = int(np.argmin(errors))
    return best + 1, bool(errors[best] == 0)


def quant_step(quality: int) -> float:
    q = 8.0 * (2.0 - max(50, min(100, quality)) / 50.0)
    return max(0.5, q)


def read_jpeg_luma(source: Union[bytes, str, os.PathLike]) -> Tuple[np.ndarray, Dict]:
    """Decoded luma (uint8, no colour conversion) and JPEG facts of a JPEG file or bytes."""
    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else open(source, "rb")
    with stream, Image.open(stream) as img:
        if (img.format or "").upper() != "JPEG":
            raise ValueError(f"not a JPEG file (format {img.format})")
        if img.mode not in ("RGB", "L"):
            raise ValueError(f"unsupported JPEG colour mode {img.mode}")
        tables = getattr(img, "quantization", None) or {}
        if 0 not in tables:
            raise ValueError("JPEG has no luma quantisation table")
        quality, exact = estimate_quality(tables[0])
        mode = img.mode
        if img.mode == "RGB":
            img.draft("YCbCr", img.size)  # ask libjpeg for YCbCr: Y is the decoded luma itself
        arr = np.asarray(img)
        luma = arr if arr.ndim == 2 else arr[:, :, 0]
        if img.mode != "L" and arr.ndim == 3 and img.mode != "YCbCr":
            raise ValueError(f"decoder did not return YCbCr (mode {img.mode})")
        sampling = "/".join(f"{h}x{v}" for _, h, v, _ in img.layer) if getattr(img, "layer", None) else None
        facts = {"width": img.size[0], "height": img.size[1], "mode": mode, "sampling": sampling,
                 "quality": quality, "quality_exact": exact,
                 "progressive": bool(img.info.get("progressive") or img.info.get("progression"))}
    return np.ascontiguousarray(luma, dtype=np.uint8), facts


def aligned_crop(height: int, width: int, max_side: int = DEFAULT_MAX_SIDE) -> Tuple[int, int, int, int]:
    """(top, left, h, w): centred, at most max_side per axis, corner on the 8 x 8 grid."""
    def axis(n):
        size = min(n, max_side)
        start = ((n - size) // 2) // 8 * 8
        return start, size
    top, h = axis(height)
    left, w = axis(width)
    return top, left, h, w


def _phase_classes(h: int, w: int) -> np.ndarray:
    rows = _FOLD[np.arange(h) % 8]
    cols = _FOLD[np.arange(w) % 8]
    return (rows[:, None] * 5 + cols[None, :]).astype(np.int64)


def dctr_from_luma(luma: np.ndarray, quality: int, max_side: Optional[int] = DEFAULT_MAX_SIDE) -> np.ndarray:
    """8,000 DCTR features of a decoded luma array whose (0, 0) is on the JPEG grid."""
    y = np.asarray(luma, dtype=np.float32)
    if y.ndim != 2:
        raise ValueError(f"expected a 2-D luma array, got shape {y.shape}")
    if max_side:
        top, left, h, w = aligned_crop(*y.shape, max_side=max_side)
        y = y[top:top + h, left:left + w]
    if y.shape[0] < 16 or y.shape[1] < 16:
        raise ValueError(f"image too small for DCTR ({y.shape[1]} x {y.shape[0]} px; need 16 x 16)")
    h, w = y.shape[0] - 7, y.shape[1] - 7
    q = quant_step(quality)
    # Separable undecimated DCT. B(k, l)[m, n] = C[k, m] * C[l, n]: m runs down the rows
    # (frequency k), n along the columns (frequency l). Horizontal pass first (8 kernels l),
    # then the vertical pass (8 kernels k) on each.
    horiz = np.stack([y[:, n:n + w] for n in range(8)])            # (8 n, H, w)
    hl = np.tensordot(C, horiz, axes=([1], [0]))                     # (8 l, H, w)
    classes = _phase_classes(h, w).reshape(-1) * (T + 1)
    out = np.empty((N_KERNELS, N_CLASSES, T + 1), dtype=np.float64)
    counts = np.bincount(classes // (T + 1), minlength=N_CLASSES).astype(np.float64)
    for l in range(8):
        vert = np.stack([hl[l, m:m + h, :] for m in range(8)])      # (8 m, h, w)
        u = np.tensordot(C, vert, axes=([1], [0]))                   # (8 k, h, w)
        r = np.minimum(T, np.rint(np.abs(u) / q)).astype(np.int64)
        for k in range(8):
            hist = np.bincount(classes + r[k].reshape(-1), minlength=N_CLASSES * (T + 1))
            out[k * 8 + l] = hist.reshape(N_CLASSES, T + 1) / counts[:, None]
    return out.reshape(-1).astype(np.float32)


def dctr_features(source: Union[bytes, str, os.PathLike], max_side: Optional[int] = DEFAULT_MAX_SIDE):
    """(features, facts) for a JPEG file or bytes; facts include the crop used."""
    luma, facts = read_jpeg_luma(source)
    if max_side:
        top, left, h, w = aligned_crop(*luma.shape, max_side=max_side)
    else:
        top, left, (h, w) = 0, 0, luma.shape
    facts["crop"] = {"top": top, "left": left, "height": h, "width": w}
    return dctr_from_luma(luma, facts["quality"], max_side=max_side), facts
