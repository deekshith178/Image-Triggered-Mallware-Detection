"""
Input-image validation shared by the API and the robustness pipeline.

The detectors read 8-bit samples (LSB statistics, 8-bit CNN input). Anything that Pillow
can decode is *not* automatically analysable: a 16-bit PNG is clamped to 0/255 by
`convert('RGB')`, and a bilevel image has no LSB plane to speak of, yet both used to come
back with a confident-looking CLEAN verdict. This module states what is accepted and
rejects the rest with a reason. See docs/supported_inputs.md for the full matrix.
"""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass

from PIL import Image

from app.config import MAX_UPLOAD_MB

# Decoded container formats (Pillow `Image.format`), not file extensions. A PNG uploaded
# as "photo.jpg" is analysed as a PNG; the extension is never trusted.
SUPPORTED_FORMATS = {"PNG", "JPEG", "BMP", "PPM"}  # PPM covers .pgm/.ppm
# 8-bit-per-sample modes. P/PA expand through the palette; CMYK/YCbCr only occur in JPEG.
SUPPORTED_MODES = {"L", "LA", "RGB", "RGBA", "P", "PA", "CMYK", "YCbCr"}
REJECTED_MODE_REASONS = {
    "1": "bilevel (1-bit) image has no 8-bit LSB plane",
    "I": "32-bit integer samples would be clamped to 8 bits",
    "F": "floating-point samples would be clamped to 8 bits",
    "I;16": "16-bit samples would be clamped to 0/255 by 8-bit conversion",
    "I;16B": "16-bit samples would be clamped to 0/255 by 8-bit conversion",
    "I;16L": "16-bit samples would be clamped to 0/255 by 8-bit conversion",
    "I;16N": "16-bit samples would be clamped to 0/255 by 8-bit conversion",
}
# CPU tiled SRNet cost grows with area; 4096x4096 is 256 tiles. Above Pillow's own
# decompression-bomb limit, Image.open raises before this check is reached.
MAX_PIXELS = 4096 * 4096
MIN_SIDE = 1
# Upload size limit enforced by the API (app/main.py) before decoding. Default 20 MiB,
# configurable with STEGOSHIELD_MAX_UPLOAD_MB (1-200); the dashboard pre-checks 20 MiB
# client-side. Not applied by validate_image_bytes, which the robustness pipeline also uses
# on files it generates itself.
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


@dataclass
class ImageValidationError(Exception):
    status_code: int
    detail: str

    def __str__(self) -> str:
        return f"{self.status_code}: {self.detail}"


def validate_image_bytes(contents: bytes) -> Image.Image:
    """Return a fully decoded PIL image, or raise ImageValidationError (400/413/415)."""
    if not contents:
        raise ImageValidationError(400, "Uploaded file is empty.")
    # Reject TIFF and BigTIFF signatures in either byte order before
    # invoking an image parser, even when a client supplies a supported MIME type.
    if contents.startswith((b"II", b"MM")) and contents[2:4] in (b"*\0", b"\0*", b"+\0", b"\0+"):
        raise ImageValidationError(415, "Unsupported image format 'TIFF'. Supported: PNG, JPEG, BMP, PGM/PPM.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            probe = Image.open(io.BytesIO(contents))
            probe.verify()
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageValidationError(413, f"Image exceeds the {MAX_PIXELS:,}-pixel limit.")
    except Exception:
        raise ImageValidationError(400, "Corrupted or unreadable image file.")

    img = Image.open(io.BytesIO(contents))
    fmt = (img.format or "").upper()
    if fmt not in SUPPORTED_FORMATS:
        raise ImageValidationError(
            415, f"Unsupported image format '{fmt or 'unknown'}'. Supported: PNG, JPEG, BMP, PGM/PPM.")
    w, h = img.size
    if w < MIN_SIDE or h < MIN_SIDE:
        raise ImageValidationError(400, f"Image has no pixels ({w}x{h}).")
    if w * h > MAX_PIXELS:
        raise ImageValidationError(413, f"Image is {w}x{h}; the limit is {MAX_PIXELS:,} pixels.")
    if img.mode in REJECTED_MODE_REASONS:
        raise ImageValidationError(
            415, f"Unsupported colour mode '{img.mode}': {REJECTED_MODE_REASONS[img.mode]}.")
    if img.mode not in SUPPORTED_MODES:
        raise ImageValidationError(415, f"Unsupported colour mode '{img.mode}'.")
    try:
        img.load()  # verify() does not decode pixel data; truncation shows up here
    except Exception:
        raise ImageValidationError(400, "Corrupted or truncated image data.")
    return img
