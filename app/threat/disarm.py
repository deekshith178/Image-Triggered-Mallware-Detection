"""
Content disarm for LSB payloads: overwrite the least significant bit of every colour sample.

Clearing the whole LSB plane destroys any payload stored in it, wherever it starts and
whatever its encoding, while changing each sample by at most one level. The output is a new
RGB PNG without metadata chunks or alpha channel.

Default mode "zero" (LSB := 0). Measured on 28 test images (20 stego across all five
families, 8 clean; PROGRESS.md 2026-10-17): every disarmed copy was re-analysed as CLEAN,
mean PSNR 53.3 dB, and no payload was recoverable. Mode "random" (LSB := random bit) also
removes payloads (51.1 dB) but a random LSB plane looks like full-capacity embedding to
steganalysis: all 28 random copies were re-analysed as STEGO_DETECTED.

Scope: only data carried in the LSB plane is removed. Payloads in higher bit planes, in
JPEG coefficients, or appended after the image data are out of scope (appended bytes and
metadata are dropped anyway, because only pixels are re-encoded).
"""

import io
import math
import secrets
from typing import Optional

import numpy as np
from PIL import Image

MODES = ("zero", "random")


def disarm_lsb(pixels: np.ndarray, mode: str = "zero", seed: Optional[int] = None) -> np.ndarray:
    """Return a copy of an (H, W, 3) uint8 array with its LSB plane overwritten."""
    if not isinstance(pixels, np.ndarray) or pixels.dtype != np.uint8:
        raise ValueError("expected a uint8 numpy array")
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) array, got shape {pixels.shape}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "zero":
        return pixels & 0xFE
    if seed is None:
        seed = int.from_bytes(secrets.token_bytes(16), "big")
    bits = np.random.default_rng(seed).integers(0, 2, size=pixels.shape, dtype=np.uint8)
    return (pixels & 0xFE) | bits


def psnr(original: np.ndarray, modified: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB (inf when identical)."""
    mse = float(np.mean((original.astype(np.float64) - modified.astype(np.float64)) ** 2))
    return math.inf if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def to_png_bytes(pixels: np.ndarray) -> bytes:
    """Encode an RGB array as a PNG without any ancillary metadata chunks."""
    buf = io.BytesIO()
    Image.fromarray(pixels, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()
