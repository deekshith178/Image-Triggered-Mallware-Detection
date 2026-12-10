"""
Conversion of any image into the DCTR JPEG rule's validated scope: grayscale, 512 x 512,
standard IJG quality 75 (the format of the ALASKA training images).

Used wherever clean images from other sources are made comparable: the multi-source DCTR
training notebook (StegoShield_Colab_JPEG_DCTR_multisource.ipynb, which embeds this file
verbatim), the independent clean check and the untouched test in tools/fit_jpeg_verdict.py.
One function, so training and testing convert images identically.
"""

from __future__ import annotations

import io

from PIL import Image

SIDE = 512
QUALITY = 75
CONVERSION = "centre square crop, Lanczos resize to 512 (no-op at 512), grayscale, PIL quality 75"


COLOUR_CONVERSION = "centre square crop, Lanczos resize to 512 (no-op at 512), RGB, PIL 4:4:4 at the given quality"


def to_colour_jpeg(source, quality: int, side: int = SIDE) -> bytes:
    """Centre square crop, resize to side x side (Lanczos), RGB, 4:4:4 JPEG at `quality`.

    The format of the ALASKA2 colour images, for testing the JPEG CNN on clean photos from
    other sources. `source` is a path or a binary file object; returns the JPEG file bytes.
    """
    with Image.open(source) as img:
        img = img.convert("RGB")
        w, h = img.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        img = img.crop((left, top, left + s, top + s))
        if img.size != (side, side):
            img = img.resize((side, side), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, subsampling=0)
        return buf.getvalue()


def to_scope_jpeg(source, side: int = SIDE, quality: int = QUALITY) -> bytes:
    """Centre square crop, resize to side x side (Lanczos), grayscale, IJG quality `quality`.

    `source` is a path or a binary file object; returns the JPEG file bytes.
    """
    with Image.open(source) as img:
        img = img.convert("L")
        w, h = img.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        img = img.crop((left, top, left + s, top + s))
        if img.size != (side, side):
            img = img.resize((side, side), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        return buf.getvalue()
