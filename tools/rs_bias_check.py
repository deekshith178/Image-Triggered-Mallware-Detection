"""
Diagnostic: is the RS Analysis payload estimator biased, or is the test fixture wrong?

tests/test_classical_detectors.py::test_rs_analysis_payload_estimation asserts
|estimate - 0.40| < 0.15 and got 0.654. This script decides which side is at fault by
sweeping known embedding rates and comparing two variants of the RS quadratic's middle
coefficient:

    transposed  b = d_-1 - d_-0 - d1 - 3*d0    (what app/classical/rs_analysis.py had)
    patched     b = d_-0 - d_-1 - d1 - 3*d0    (Fridrich, Goljan & Du 2001 — now in place)

`patched` is what the module computes today. This script keeps `transposed` alongside it as
the before/after evidence for that change.

A correct estimator should track ground truth across the whole sweep, not just at 0.4 — a
single-point agreement can be coincidence, which is why the fix was justified by matching
the published formula term-by-term rather than by tuning to one rate.

Run:  python tools/rs_bias_check.py
"""

import os
import sys
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.classical.rs_analysis import _flip_pos, _flip_neg, _variation
from data.embed_stego import embed_lsb_replacement


def clean_image():
    """Same fixture as tests/test_classical_detectors.py."""
    rng = np.random.default_rng(42)
    x = np.linspace(0, 4 * np.pi, 512)
    y = np.linspace(0, 4 * np.pi, 512)
    xx, yy = np.meshgrid(x, y)
    raw_noise = rng.normal(0, 12, size=(512, 512))
    smooth_noise = gaussian_filter(raw_noise, sigma=1.2)
    pattern = 127 + 55 * np.sin(xx) * np.cos(yy) + smooth_noise
    return np.clip(pattern, 0, 255).astype(np.uint8)


def _groups(pixels, block_size=4):
    h, w = pixels.shape
    n = (w // block_size) * h
    return pixels[:, :(w // block_size) * block_size].reshape((n, block_size)), n


def _apply_mask(blocks, mask):
    out = blocks.copy()
    for idx, m in enumerate(mask):
        if m == 1:
            out[:, idx] = _flip_pos(out[:, idx])
        elif m == -1:
            out[:, idx] = _flip_neg(out[:, idx])
    return out


def rs_curves(pixels, block_size=4):
    """Return (d0, d0_neg, d1, d1_neg) for one image."""
    blocks, n = _groups(pixels, block_size)
    mask_pos = np.array([0, 1, 1, 0][:block_size], dtype=np.int8)
    mask_neg = -mask_pos

    def d_pair(base_blocks):
        f_base = _variation(base_blocks)
        f_m = _variation(_apply_mask(base_blocks, mask_pos))
        f_nm = _variation(_apply_mask(base_blocks, mask_neg))
        d_m = (np.sum(f_m > f_base) - np.sum(f_m < f_base)) / float(n)
        d_nm = (np.sum(f_nm > f_base) - np.sum(f_nm < f_base)) / float(n)
        return d_m, d_nm

    d0, d0_neg = d_pair(blocks)
    d1, d1_neg = d_pair(_flip_pos(blocks))
    return d0, d0_neg, d1, d1_neg


def solve(d0, d0_neg, d1, d1_neg, variant):
    a = 2.0 * (d1 + d0)
    if variant == 'transposed':
        b = d1_neg - d0_neg - d1 - 3.0 * d0
    else:  # 'patched' — matches app/classical/rs_analysis.py and Fridrich et al. 2001
        b = d0_neg - d1_neg - d1 - 3.0 * d0
    c = d0 - d0_neg

    if abs(a) < 1e-7:
        if abs(b) < 1e-7:
            return 0.0
        x = -c / b
        return x / (x - 0.5) if abs(x - 0.5) > 1e-7 else 0.0

    disc = b * b - 4.0 * a * c
    if disc < 0:
        return 0.0
    sq = np.sqrt(disc)
    r1 = (-b + sq) / (2.0 * a)
    r2 = (-b - sq) / (2.0 * a)
    r = r1 if abs(r1) < abs(r2) else r2
    return r / (r - 0.5) if abs(r - 0.5) > 1e-7 else 0.0


def main():
    cover = clean_image()
    rates = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.80, 1.00]

    print(f"{'true bpp':>9} | {'transposed':>10} {'err':>8} | {'patched':>9} {'err':>8} | "
          f"{'changed':>8}")
    print("-" * 68)

    err_old, err_new = [], []
    for p in rates:
        stego = embed_lsb_replacement(cover, payload_bpp=p, seed=123) if p > 0 else cover.copy()
        changed = np.count_nonzero((cover & 1) != (stego & 1)) / cover.size

        d0, d0_neg, d1, d1_neg = rs_curves(stego)
        old = float(np.clip(solve(d0, d0_neg, d1, d1_neg, 'transposed'), 0.0, 1.0))
        new = float(np.clip(solve(d0, d0_neg, d1, d1_neg, 'patched'), 0.0, 1.0))

        err_old.append(abs(old - p))
        err_new.append(abs(new - p))
        print(f"{p:9.2f} | {old:10.4f} {old - p:+8.4f} | {new:9.4f} {new - p:+8.4f} | "
              f"{changed:8.4f}")

    mean_old, mean_new = float(np.mean(err_old)), float(np.mean(err_new))
    max_old, max_new = float(np.max(err_old)), float(np.max(err_new))

    print("-" * 68)
    print(f"mean |error|   transposed={mean_old:.4f}   patched={mean_new:.4f}")
    print(f"max  |error|   transposed={max_old:.4f}   patched={max_new:.4f}")
    print()

    # 'changed' is the measured LSB change rate. For LSB *replacement* at p bpp it should sit
    # near p/2, since half the selected pixels already carry the intended bit. RS estimates
    # the message length p, so it is p — not the change rate — that the estimate must match.
    if mean_new < mean_old:
        print(f"VERDICT: the patched coefficient tracks ground truth better "
              f"(mean |error| {mean_new:.4f} vs {mean_old:.4f}). This confirms the "
              f"term-by-term reading against Fridrich et al. (2001); the transposed "
              f"first two terms of `b` were the source of the upward bias.")
    else:
        print(f"VERDICT: the patch did NOT improve accuracy "
              f"(mean |error| {mean_new:.4f} vs {mean_old:.4f}). Revert the change to "
              f"app/classical/rs_analysis.py and look elsewhere — most likely at "
              f"_variation() or the root-selection rule, not the coefficient.")


if __name__ == '__main__':
    main()
