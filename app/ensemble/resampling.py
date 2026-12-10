"""
Pixel-grid check for upscaled inputs, used by the decision policy's input-scope section.

Why: the detectors and the decision thresholds were validated on images at their native
resolution. Upscaling changes what a 256 px model window contains (nearest x2 raised the
measured SRNet clean false-alarm rate from 0.5% to 28.5% in reports/robustness/
srnet_run2_test_200/), so an upscaled image is outside the validated scope.

What it looks at (pixel array only; mode, alpha, metadata and file size are never used,
because in this dataset clean files are RGBA with metadata and stego files RGB):

  nearest_duplication  Nearest-neighbour upscaling by k copies source lines, so the adjacent
                       line pairs at k - 1 of every k positions are exactly identical. Each
                       axis counts the adjacent line pairs that are NOT identical at every
                       phase of periods 2..5; an upscaled axis has (almost) none at one phase.
  linear_x2            Bilinear x2 upscaling makes every output pair a mix of two source
                       pixels, so the third difference x[i] - 3x[i+1] + 3x[i+2] - x[i+3]
                       is within uint8 rounding (|.| <= 4) at every other position.
                       Counted the same way with period 2.

  phase score = 1 - (c_phase + 1) / (c_other + 1)
     c_phase  line positions at that phase with any non-identical / out-of-tolerance pixel
     c_other  the mean of that count over the other phases of the same period
  The +1 keeps images with few such lines (flat graphics) from scoring high by chance: a
  phase with 0 of an expected 10 scores 0.91, 0 of 400 scores 0.998.

  pattern score = the smaller of the two axes' best phase scores (both axes must show it);
  score         = the larger of the two pattern scores.

Natural flat regions are identical at every phase, so they lower c at all phases alike and do
not raise the score. Not detected: bicubic / Lanczos upscaling, nearest at non-integer factors
(partially; Pillow's rounding makes the copies irregular), upscaling along one axis only, and
any upscaled image that was modified afterwards (noise, re-compression, LSB embedding
across the whole image). Measured rates: reports/resampling_check/ and docs/decision_policy.md.
"""

from __future__ import annotations

import numpy as np

DUPLICATION_PERIODS = (2, 3, 4, 5)
LINEAR_PERIODS = (2,)
# Four rounded uint8 values enter the third difference with weights 1, 3, 3, 1.
LINEAR_TOLERANCE = 4

NEAREST_DUPLICATION = "nearest_duplication"
LINEAR_X2 = "linear_x2"
PATTERN_DESCRIPTIONS = {
    NEAREST_DUPLICATION: "nearest-neighbour upscaling (adjacent rows and columns repeat "
                         "exactly at a fixed period)",
    LINEAR_X2: "bilinear x2 upscaling (every other row and column is an exact linear mix of "
               "its neighbours)",
}


def phase_score(flagged, periods) -> tuple[float, int | None, int | None]:
    """
    Best smoothed 'quiet phase' score over (period, phase) for a 1-D bool array whose
    entry j says whether line position j shows a difference. Returns (score, period, phase);
    (0.0, None, None) when no period fits at least twice or no phase scores above 0.
    """
    flagged = np.asarray(flagged, dtype=bool)
    n = flagged.size
    best, best_k, best_phase = 0.0, None, None
    for k in periods:
        m = (n // k) * k
        if k < 2 or m < 2 * k:
            continue
        counts = flagged[:m].reshape(-1, k).sum(axis=0).astype(np.float64)
        total = counts.sum()
        for phase in range(k):
            other = (total - counts[phase]) / (k - 1)
            score = 1.0 - (counts[phase] + 1.0) / (other + 1.0)
            if score > best:
                best, best_k, best_phase = float(score), k, phase
    return best, best_k, best_phase


def _as_hwc(image) -> np.ndarray:
    a = np.asarray(image)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or a.shape[2] < 1:
        raise ValueError(f"expected an HxW or HxWxC pixel array, got shape {a.shape}")
    if a.dtype != np.uint8:
        raise ValueError(f"expected uint8 pixels, got {a.dtype}")
    return a


def _nonidentical_lines(a: np.ndarray, axis: int) -> np.ndarray:
    """Bool per adjacent line pair along `axis` (0: rows i/i+1, 1: columns j/j+1)."""
    if axis == 0:
        diff = a[1:] != a[:-1]
        return diff.any(axis=(1, 2))
    diff = a[:, 1:] != a[:, :-1]
    return diff.any(axis=(0, 2))


def _linear_violations(a: np.ndarray, axis: int) -> np.ndarray:
    """Bool per position j: |third difference over lines j..j+3| > tolerance for any pixel."""
    n = a.shape[axis]
    if n < 4:
        return np.zeros(0, dtype=bool)
    out = np.zeros(n - 3, dtype=bool)
    other = 1 - axis
    for c in range(a.shape[2]):  # one channel at a time keeps the int16 temporaries small
        x = a[:, :, c].astype(np.int16)
        if axis == 0:
            d3 = x[:-3] - 3 * x[1:-2] + 3 * x[2:-1] - x[3:]
        else:
            d3 = x[:, :-3] - 3 * x[:, 1:-2] + 3 * x[:, 2:-1] - x[:, 3:]
        out |= (np.abs(d3) > LINEAR_TOLERANCE).any(axis=other)
    return out


def _pattern(a: np.ndarray, lines_fn, periods) -> dict:
    axes = {}
    for name, axis in (("rows", 0), ("columns", 1)):
        score, k, phase = phase_score(lines_fn(a, axis), periods)
        axes[name] = {"score": round(score, 4), "period": k, "phase": phase}
    return {"score": min(axes["rows"]["score"], axes["columns"]["score"]), **axes}


def resampling_evidence(image) -> dict:
    """
    Upscaling evidence for an HxW or HxWxC uint8 pixel array (the RGB decode).

    Returns {"score", "pattern", "patterns": {name: {"score", "rows", "columns"}}, "height",
    "width"}. `score` lies in [0, 1); `pattern` names the stronger pattern (None when both
    scores are 0). The decision policy compares `score` with its resampling threshold.
    """
    a = _as_hwc(image)
    patterns = {NEAREST_DUPLICATION: _pattern(a, _nonidentical_lines, DUPLICATION_PERIODS),
                LINEAR_X2: _pattern(a, _linear_violations, LINEAR_PERIODS)}
    name = max(patterns, key=lambda p: patterns[p]["score"])
    score = patterns[name]["score"]
    return {"score": score, "pattern": name if score > 0 else None, "patterns": patterns,
            "height": int(a.shape[0]), "width": int(a.shape[1])}
