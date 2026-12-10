"""
Payload-integrity checks: does a transformed stego copy still carry its payload?

The dataset's embedder writes message bits sequentially into the LSBs of the RGB samples,
row-major and channel-interleaved from sample 0 (R of pixel (0,0), then G, then B, ...).
Covers and stego differ only in bit 0. The payload region is therefore recovered from the
matched cover: it is the prefix [0, last differing sample]. Within that prefix about half
of the message bits coincide with the cover's LSBs, so the *message* is defined as the
stego image's LSBs over the whole prefix, not only the changed samples.

Status definitions (per transformed stego copy):

* ``preserved`` — a sequential extractor reading the copy's own raster order from sample 0
  returns the message bit-exactly.
* ``altered_intact``    — not sequentially extractable, but at the transform's
  corresponding positions at least 99% of the surviving message bits are exact
  (BER <= INTACT_BER): the embedding is physically present, only displaced (crop offset,
  pixel duplication) or truncated. Still a valid positive for presence detection.
* ``altered_corrupted`` — bits survive better than chance (one-sided binomial test vs 0.5,
  p < ALPHA) but with BER > INTACT_BER, e.g. grayscale or JPEG re-encoding of mostly flat
  graphics. Residual correlation only; *not* counted as a valid stego example.
* ``destroyed`` — no payload position survives, or the surviving bits are statistically
  indistinguishable from coin flips. Not a valid stego example.

Valid positives for payload-verified metrics: ``preserved`` + ``altered_intact``.
* ``unverified`` — the cover/stego pair differs above bit 0 or in shape, so the payload
  region cannot be derived.
* ``empty``     — the stego file's LSBs are identical to its cover (nothing to track).
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from PIL import Image
from scipy.stats import binomtest

ALPHA = 0.01
INTACT_BER = 0.01
STATUSES = ("preserved", "altered_intact", "altered_corrupted", "destroyed", "unverified", "empty")
VALID_POSITIVE = ("preserved", "altered_intact")
INVALID_POSITIVE = ("altered_corrupted", "destroyed")


def load_rgb(path) -> np.ndarray:
    """Decode exactly as the RGB detectors do: Pillow convert('RGB'), alpha dropped."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.uint8)


def payload_extent(cover_rgb: np.ndarray, stego_rgb: np.ndarray) -> Dict:
    """Locate the sequential payload prefix from a matched cover/stego pair."""
    if cover_rgb.shape != stego_rgb.shape:
        return {"status": "unverified", "reason": f"shape {cover_rgb.shape} vs {stego_rgb.shape}",
                "n_samples": 0}
    diff = np.bitwise_xor(cover_rgb, stego_rgb).reshape(-1)
    high = int(np.count_nonzero(diff >> 1))
    if high:
        return {"status": "unverified", "reason": f"{high} samples differ above the LSB",
                "n_samples": 0}
    changed = np.flatnonzero(diff & 1)
    if changed.size == 0:
        return {"status": "empty", "reason": "stego LSBs identical to cover", "n_samples": 0}
    n = int(changed[-1]) + 1
    w = cover_rgb.shape[1]
    return {
        "status": "ok",
        "n_samples": n,
        "changed_samples": int(changed.size),
        "last_row": int((n - 1) // (w * 3)),
        "change_density": round(changed.size / n, 4),
    }


def assess_payload(stego_rgb: np.ndarray, transformed_rgb: np.ndarray, extent: Dict,
                   point_map) -> Dict:
    """Compare the transformed copy's LSBs with the original message bits."""
    if extent.get("status") != "ok":
        return {"payload_status": extent.get("status", "unverified"),
                "payload_samples": 0, "payload_retained_fraction": None,
                "payload_ber": None, "payload_seq_extractable": False,
                "payload_binom_p": None}

    n = extent["n_samples"]
    h, w = stego_rgb.shape[:2]
    out_h, out_w = transformed_rgb.shape[:2]
    message = stego_rgb.reshape(-1)[:n] & 1

    out_flat = transformed_rgb.reshape(-1)
    seq_ok = bool(out_flat.size >= n and np.array_equal(out_flat[:n] & 1, message))

    idx = np.arange(n, dtype=np.int64)
    ys, xs, cs = idx // (w * 3), (idx // 3) % w, idx % 3
    y2, x2, valid = point_map(ys, xs, h, w, out_h, out_w)
    m = int(valid.sum())
    retained = m / n
    ber: Optional[float] = None
    p_value: Optional[float] = None
    if m:
        bits = transformed_rgb[y2[valid], x2[valid], cs[valid]] & 1
        errors = int(np.count_nonzero(bits != message[valid]))
        ber = errors / m
        p_value = float(binomtest(errors, m, 0.5, alternative="less").pvalue)

    if seq_ok:
        status = "preserved"
    elif m == 0:
        status = "destroyed"
    elif ber is not None and ber <= INTACT_BER:
        status = "altered_intact"
    elif p_value is not None and p_value < ALPHA:
        status = "altered_corrupted"
    else:
        status = "destroyed"

    return {
        "payload_status": status,
        "payload_samples": n,
        "payload_retained_fraction": round(retained, 6),
        "payload_ber": round(ber, 6) if ber is not None else None,
        "payload_seq_extractable": seq_ok,
        "payload_binom_p": p_value,
    }


def lsb_plane_change(original_rgb: np.ndarray, transformed_rgb: np.ndarray, point_map) -> Dict:
    """Whole-image comparison (any label): are the decoded pixels / LSB plane unchanged?"""
    h, w = original_rgb.shape[:2]
    out_h, out_w = transformed_rgb.shape[:2]
    identical = bool(original_rgb.shape == transformed_rgb.shape
                     and np.array_equal(original_rgb, transformed_rgb))
    ys, xs = np.mgrid[0:h, 0:w]
    ys, xs = ys.reshape(-1), xs.reshape(-1)
    y2, x2, valid = point_map(ys, xs, h, w, out_h, out_w)
    if not valid.any():
        return {"pixels_identical": identical, "lsb_change_rate": None}
    a = original_rgb[ys[valid], xs[valid]] & 1
    b = transformed_rgb[y2[valid], x2[valid]] & 1
    return {"pixels_identical": identical,
            "lsb_change_rate": round(float(np.mean(a != b)), 6)}
