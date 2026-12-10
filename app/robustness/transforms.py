"""
Controlled, deterministic image transformations for robustness testing.

Every transform is a pure function of the input image plus the parameters recorded in its
`params` dict, so a run can be regenerated exactly from the report. Each transform also
declares:

* `domain`  — 'spatial' (output is a lossless PNG) or 'jpeg' (output is a lossy JPEG).
  Results from the two domains are reported separately; a JPEG copy of a PNG-LSB stego
  image is not a JPEG steganography example.
* `point_map` — where an input pixel (y, x) lands in the output, so payload integrity can
  be checked position by position instead of being assumed.

Class symmetry. In this dataset every clean cover is RGBA with text/dpi chunks and every
stego file is RGB without chunks, so "the same operation" is not automatically the same
treatment: Pillow resamples RGBA with premultiplied alpha, which changes ~3% of a cover's
pixels (up to 255 levels, under alpha = 0) relative to resampling its RGB decode, while the
stego file never takes that path. Therefore:

* Pixel transforms (resize, crop, colour, JPEG) start from ``img.convert('RGB')`` — exactly
  what the RGB detectors decode — and save RGB/L/P output without metadata, with identical
  encoder settings for both classes (``PIXEL_PNG_SAVE``). Clean and stego copies of a pixel
  transform therefore share one container.
* Container transforms (recompression, metadata strip/inject) deliberately keep the source
  mode and container, because their only purpose is to show that detector scores do not
  depend on it. Their results are invariance checks, not robustness evidence; the original
  container difference between the classes persists through them by design.
"""

from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, PngImagePlugin

SPATIAL = "spatial"
JPEG = "jpeg"


PIXEL_FAMILIES = ("resize", "crop", "color", "jpeg_recompression")


class TransformNotApplicable(ValueError):
    """The transform's parameters do not fit this image (e.g. crop larger than the image)."""


# --- point maps ---------------------------------------------------------------------------
# Signature: (ys, xs, in_h, in_w, out_h, out_w) -> (ys_out, xs_out, valid_mask)

def _identity_map(ys, xs, in_h, in_w, out_h, out_w):
    valid = (ys < out_h) & (xs < out_w)
    return ys, xs, valid


def _offset_map(top: int, left: int):
    def fn(ys, xs, in_h, in_w, out_h, out_w):
        y2, x2 = ys - top, xs - left
        valid = (y2 >= 0) & (y2 < out_h) & (x2 >= 0) & (x2 < out_w)
        return y2, x2, valid
    return fn


def _scale_map(ys, xs, in_h, in_w, out_h, out_w):
    """Nearest corresponding output pixel for a pure rescale (pixel-centre convention)."""
    y2 = np.floor((ys + 0.5) * out_h / in_h).astype(np.int64)
    x2 = np.floor((xs + 0.5) * out_w / in_w).astype(np.int64)
    y2 = np.clip(y2, 0, out_h - 1)
    x2 = np.clip(x2, 0, out_w - 1)
    return y2, x2, np.ones_like(ys, dtype=bool)


def _upscale_nearest_map(factor: int):
    def fn(ys, xs, in_h, in_w, out_h, out_w):
        return ys * factor, xs * factor, np.ones_like(ys, dtype=bool)
    return fn


# --- metadata helpers ---------------------------------------------------------------------

def _png_metadata_kwargs(img: Image.Image) -> dict:
    """Save kwargs that carry the source PNG's text chunks and dpi through a re-encode."""
    kwargs = {}
    text = getattr(img, "text", None) or {}
    if text:
        info = PngImagePlugin.PngInfo()
        for k, v in text.items():
            info.add_text(str(k), str(v))
        kwargs["pnginfo"] = info
    if "dpi" in img.info:
        kwargs["dpi"] = tuple(float(v) for v in img.info["dpi"])
    return kwargs


@dataclass(frozen=True)
class Transform:
    name: str
    family: str
    domain: str
    description: str
    params: Dict
    op: Optional[Callable[[Image.Image], Tuple[Image.Image, dict]]]  # None => byte copy
    point_map: Callable = _identity_map
    ext: str = ".png"

    @property
    def pixel_transform(self) -> bool:
        return self.family in PIXEL_FAMILIES

    def describe(self) -> dict:
        return {"name": self.name, "family": self.family, "domain": self.domain,
                "description": self.description, "params": dict(self.params),
                "output_extension": self.ext,
                "input": ("RGB decode of either class (alpha dropped, not composited)"
                          if self.pixel_transform else "source file, mode and container kept"),
                "output_metadata": ("none; identical encoder settings for both classes"
                                    if self.pixel_transform else "per transform (see params)")}


# --- operations ---------------------------------------------------------------------------
# Each op returns (output_image, save_kwargs). Format is chosen from Transform.ext.

def _resave(compress_level: int):
    def op(img):
        kw = _png_metadata_kwargs(img)
        kw["compress_level"] = compress_level
        return img.copy(), kw
    return op


def _strip_metadata(img):
    # Same pixels and mode, no ancillary text/dpi chunks.
    return img.copy(), {"compress_level": 6}


def _add_metadata(img):
    kw = _png_metadata_kwargs(img)
    info = kw.get("pnginfo") or PngImagePlugin.PngInfo()
    info.add_text("Comment", "stegoshield-robustness-test")
    info.add_itxt("Description", "metadata injection test chunk", lang="en")
    kw["pnginfo"] = info
    kw["dpi"] = (300.0, 300.0)
    kw["compress_level"] = 6
    return img.copy(), kw


def _container_normalize(img):
    # The dataset's covers are RGBA + metadata and its stego files are RGB without
    # metadata. Normalising both to RGB/no-metadata removes that container difference;
    # detectors that decode to RGB must be unaffected.
    return img.convert("RGB"), {"compress_level": 6}


PIXEL_PNG_SAVE = {"compress_level": 6}  # same for both classes; no text/dpi chunks


def _resize(size_fn, resample):
    def op(img):
        w, h = img.size
        nw, nh = size_fn(w, h)
        if nw < 1 or nh < 1:
            raise TransformNotApplicable(f"resize to {nw}x{nh} from {w}x{h}")
        # Resample the RGB decode: resizing RGBA premultiplies alpha and would treat
        # covers (RGBA) differently from stego files (RGB).
        return img.convert("RGB").resize((nw, nh), resample), dict(PIXEL_PNG_SAVE)
    return op


def _crop(box_fn):
    def op(img):
        w, h = img.size
        l, t, r, b = box_fn(w, h)
        if not (0 <= l < r <= w and 0 <= t < b <= h):
            raise TransformNotApplicable(f"crop box {(l, t, r, b)} outside {w}x{h}")
        return img.convert("RGB").crop((l, t, r, b)), dict(PIXEL_PNG_SAVE)
    return op


def _convert(fn):
    """Colour conversion applied to the RGB decode of either class."""
    def op(img):
        return fn(img.convert("RGB")), dict(PIXEL_PNG_SAVE)
    return op


def _jpeg(quality: int, subsampling: int):
    def op(img):
        # JPEG cannot hold alpha; drop it exactly as the detectors' RGB decode does.
        return img.convert("RGB"), {"quality": quality, "subsampling": subsampling,
                                    "optimize": False, "progressive": False}
    return op


def _center_box(frac: float):
    def fn(w, h):
        cw, ch = int(w * frac), int(h * frac)
        l, t = (w - cw) // 2, (h - ch) // 2
        return l, t, l + cw, t + ch
    return fn


def _center_offset(frac: float):
    def fn(ys, xs, in_h, in_w, out_h, out_w):
        l, t, _, _ = _center_box(frac)(in_w, in_h)
        return _offset_map(t, l)(ys, xs, in_h, in_w, out_h, out_w)
    return fn


def build_transforms() -> Dict[str, Transform]:
    """The full, ordered registry. Parameters here are what the report records."""
    T = []
    T.append(Transform("original_copy", "identity", SPATIAL,
                       "Byte-for-byte copy of the held-out source file (baseline).",
                       {}, None))
    # Recompression (lossless PNG re-encode)
    T.append(Transform("png_recompress_l0", "recompression", SPATIAL,
                       "Re-encode PNG with zlib level 0; metadata and mode kept.",
                       {"format": "PNG", "compress_level": 0}, _resave(0)))
    T.append(Transform("png_recompress_l9", "recompression", SPATIAL,
                       "Re-encode PNG with zlib level 9; metadata and mode kept.",
                       {"format": "PNG", "compress_level": 9}, _resave(9)))
    # Metadata
    T.append(Transform("metadata_strip", "metadata", SPATIAL,
                       "Re-encode PNG without text/dpi chunks; pixels and mode kept.",
                       {"format": "PNG", "keep_text": False, "keep_dpi": False}, _strip_metadata))
    T.append(Transform("metadata_inject", "metadata", SPATIAL,
                       "Add tEXt Comment, iTXt Description and dpi=300; pixels and mode kept.",
                       {"format": "PNG", "added_text": ["Comment", "Description"], "dpi": 300},
                       _add_metadata))
    T.append(Transform("container_normalize", "metadata", SPATIAL,
                       "Convert to RGB (alpha dropped, no compositing) and strip metadata.",
                       {"format": "PNG", "mode": "RGB", "keep_text": False}, _container_normalize))
    # Colour conversion
    T.append(Transform("color_rgba", "color", SPATIAL,
                       "RGB decode -> RGBA with opaque alpha (both classes).",
                       {"mode": "RGBA"}, _convert(lambda im: im.convert("RGBA"))))
    T.append(Transform("color_grayscale", "color", SPATIAL,
                       "RGB decode -> 8-bit grayscale L (ITU-R 601-2 luma), saved as L PNG.",
                       {"mode": "L", "pil_matrix": "L = R*299/1000 + G*587/1000 + B*114/1000"},
                       _convert(lambda im: im.convert("L"))))
    T.append(Transform("color_gray_to_rgb", "color", SPATIAL,
                       "Grayscale then back to 3-channel RGB (R=G=B=L).",
                       {"mode": "RGB", "via": "L"},
                       _convert(lambda im: im.convert("L").convert("RGB"))))
    T.append(Transform("color_ycbcr_roundtrip", "color", SPATIAL,
                       "RGB -> YCbCr -> RGB with 8-bit rounding at each step.",
                       {"mode": "RGB", "via": "YCbCr"},
                       _convert(lambda im: im.convert("YCbCr").convert("RGB"))))
    T.append(Transform("color_palette256", "color", SPATIAL,
                       "Median-cut quantisation to a 256-colour palette, no dithering.",
                       {"mode": "P", "colors": 256, "method": "MEDIANCUT", "dither": "NONE"},
                       _convert(lambda im: im.quantize(
                           colors=256, method=Image.Quantize.MEDIANCUT,
                           dither=Image.Dither.NONE))))
    # Resizing
    T.append(Transform("resize_nearest_x2", "resize", SPATIAL,
                       "Nearest-neighbour upscale x2 (pixels duplicated, none averaged).",
                       {"scale": 2.0, "resample": "NEAREST"},
                       _resize(lambda w, h: (2 * w, 2 * h), Image.Resampling.NEAREST),
                       _upscale_nearest_map(2)))
    T.append(Transform("resize_bilinear_half", "resize", SPATIAL,
                       "Bilinear downscale to 0.5x (Pillow antialiasing filter).",
                       {"scale": 0.5, "resample": "BILINEAR"},
                       _resize(lambda w, h: (w // 2, h // 2), Image.Resampling.BILINEAR),
                       _scale_map))
    T.append(Transform("resize_lanczos_0p9", "resize", SPATIAL,
                       "Lanczos downscale to 0.9x.",
                       {"scale": 0.9, "resample": "LANCZOS"},
                       _resize(lambda w, h: (int(round(0.9 * w)), int(round(0.9 * h))),
                               Image.Resampling.LANCZOS),
                       _scale_map))
    # Cropping
    T.append(Transform("crop_bottom_64", "crop", SPATIAL,
                       "Remove the bottom 64 rows; origin and row width unchanged.",
                       {"box": "(0, 0, W, H-64)", "removed_rows_bottom": 64},
                       _crop(lambda w, h: (0, 0, w, h - 64)), _offset_map(0, 0)))
    T.append(Transform("crop_right_64", "crop", SPATIAL,
                       "Remove the right 64 columns; origin kept, row width changes.",
                       {"box": "(0, 0, W-64, H)", "removed_cols_right": 64},
                       _crop(lambda w, h: (0, 0, w - 64, h)), _offset_map(0, 0)))
    T.append(Transform("crop_topleft_8", "crop", SPATIAL,
                       "Remove the top 8 rows and left 8 columns (shifts the origin).",
                       {"box": "(8, 8, W, H)", "removed_rows_top": 8, "removed_cols_left": 8},
                       _crop(lambda w, h: (8, 8, w, h)), _offset_map(8, 8)))
    T.append(Transform("crop_center_half", "crop", SPATIAL,
                       "Centre crop to half width and height.",
                       {"box": "centre, 0.5W x 0.5H", "fraction": 0.5},
                       _crop(_center_box(0.5)), _center_offset(0.5)))
    # JPEG recompression: a domain change, reported separately.
    for q, ss in ((95, 0), (95, 2), (75, 2)):
        tag = {0: "444", 2: "420"}[ss]
        T.append(Transform(f"jpeg_q{q}_{tag}", "jpeg_recompression", JPEG,
                           f"Decode, drop alpha, encode baseline JPEG quality {q}, chroma {tag}.",
                           {"format": "JPEG", "quality": q, "subsampling": f"4:{tag[1]}:{tag[2]}",
                            "pil_subsampling": ss, "optimize": False, "progressive": False},
                           _jpeg(q, ss), _identity_map, ".jpg"))
    return {t.name: t for t in T}


TRANSFORMS = build_transforms()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_transform(transform: Transform, src: Path, dst_dir: Path) -> Path:
    """Write the transformed copy of `src` into `dst_dir`; return its path. `src` is only read."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / (Path(src).stem + transform.ext)
    if Path(src).resolve() == dst.resolve():
        raise ValueError("refusing to overwrite the source image")
    if transform.op is None:
        shutil.copyfile(src, dst)
        return dst
    with Image.open(src) as img:
        img.load()
        out, save_kwargs = transform.op(img)
        fmt = "JPEG" if transform.ext == ".jpg" else "PNG"
        out.save(dst, format=fmt, **save_kwargs)
    return dst


def select_transforms(names: Optional[List[str]] = None) -> List[Transform]:
    if not names or names == ["all"]:
        return list(TRANSFORMS.values())
    unknown = [n for n in names if n not in TRANSFORMS]
    if unknown:
        raise ValueError(f"Unknown transforms {unknown}. Available: {list(TRANSFORMS)}")
    chosen = [TRANSFORMS[n] for n in names]
    if "original_copy" not in names:
        chosen.insert(0, TRANSFORMS["original_copy"])  # always needed as the baseline
    return chosen
