"""
Sequential (prefix) LSB-replacement detectors.

Both detectors target LSB replacement written sequentially from pixel (0, 0) in raster
order, which is how every stego image in this project's dataset was produced
(64-bit big-endian length header, then a plaintext payload, B,G,R bit order per pixel).
Whole-image statistics (chi-square, RS, SPA) cannot see payloads of ~150 LSBs out of
786,432; a detector that looks at the start of the raster-order stream can.

Two candidates, both operating on decoded RGB (or grayscale) pixel arrays only, never on
file-level properties (colour mode, PNG chunks, file size):

(a) ``analyze_sequential_chi_square`` - Westfeld & Pfitzmann's pair-of-values chi-square
    evaluated over growing raster-order prefixes, for the interleaved sample stream and for
    each channel. It reports the largest prefix whose p-value is still consistent with
    embedding. It assumes only that embedding is sequential from the first sample, the
    standard assumption of the sequential chi-square attack. The test's null hypothesis is
    "pairs (2k, 2k+1) are equally frequent", which holds when the message bits are uniform
    (encrypted/compressed). Plaintext ASCII payloads are biased (bit 7 of every byte is 0),
    so on plaintext the p-value does not stay near 1 over the embedded prefix.

(b) ``analyze_prefix_lsb_text`` - extracts the LSB bit stream of the first N pixels and
    tests whether it decodes to text: a likelihood ratio of "mostly printable ASCII"
    against uniform bytes (natural-image LSB planes are close to uniform), counting only
    bytes that do not repeat a short period or the previous image row, so flat colours,
    dithers and row-repeated textures are not read as text. This USES KNOWLEDGE OF THE
    EMBEDDING ORDER (sequential from pixel (0, 0), raster order) and of the payload type
    (text). It is a format-aware forensic check in
    the style of LSB-stream extraction tools, not a general steganalysis method: it does
    not detect randomly scattered, adaptive, or compressed/encrypted payloads in textured
    covers. Channel order, bit packing order and byte alignment are searched, not assumed.
"""

from itertools import permutations
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image
from scipy.stats import chi2

# Printable ASCII plus TAB, LF, CR.
_PRINTABLE = np.zeros(256, dtype=bool)
_PRINTABLE[32:127] = True
_PRINTABLE[[9, 10, 13]] = True
# Null probability that a uniform byte is printable and repeats neither reference byte
# (the bits PERIOD_BITS earlier and one image row earlier; see below).
P_NULL_PRINTABLE = float(_PRINTABLE.mean()) * (255.0 / 256.0) ** 2
# Minimum printable fraction the text hypothesis allows (ASCII scripts/URLs are ~0.85-1.0).
TEXT_DENSITY_MIN = 0.7
# Bytes that repeat the bits 24 positions earlier (pixel periods 1/2/4/8 in any stream:
# flat colours, dithers) or one image row earlier (row-repeated texture) are not counted.
PERIOD_BITS = 24

DEFAULT_PREFIX_BYTES: Tuple[int, ...] = (
    16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 192, 256, 384, 512, 768,
    1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288,
)
# Window starts: none / 32-bit / 64-bit header, then deeper starts so that text after a
# long run of one repeated character (seen in some script payloads) is still reached.
# Under sequential embedding every window inside the payload prefix is payload.
DEFAULT_START_BYTES: Tuple[int, ...] = (0, 4, 8, 512, 1024, 2048, 4096, 8192)


def _load_pixels(image_input) -> np.ndarray:
    """Return an (H, W, C) uint8 array; RGBA/P/L files are converted to RGB first."""
    if isinstance(image_input, (str, bytes)) or hasattr(image_input, "__fspath__"):
        with Image.open(image_input) as img:
            arr = np.array(img.convert("RGB"), dtype=np.uint8)
    elif isinstance(image_input, np.ndarray):
        arr = image_input
    else:
        raise TypeError("image_input must be a file path or a numpy ndarray")

    if arr.dtype != np.uint8:
        raise ValueError(f"expected uint8 pixel values, got {arr.dtype}")
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.ndim != 3 or arr.shape[2] not in (1, 3):
        raise ValueError(f"expected (H, W), (H, W, 1) or (H, W, 3) array, got shape {arr.shape}")
    return arr


def _stream_orders(n_channels: int) -> Dict[str, Tuple[int, ...]]:
    """Channel orders tried for the interleaved stream, plus every single channel."""
    if n_channels == 1:
        return {"L": (0,)}
    names = "RGB"
    orders = {"".join(names[c] for c in p): p for p in permutations(range(3))}
    orders.update({names[c]: (c,) for c in range(3)})
    return orders


# ---------------------------------------------------------------------------------------
# (a) Westfeld sequential pair-of-values chi-square
# ---------------------------------------------------------------------------------------

def _prefix_grid(n: int, start: int = 64, per_octave: int = 4) -> np.ndarray:
    """Geometric prefix lengths from ``start`` to ``n`` (always ending at ``n``)."""
    if n <= start:
        return np.array([n], dtype=np.int64)
    count = int(np.ceil(np.log2(n / start) * per_octave)) + 1
    grid = np.unique(np.round(start * 2.0 ** (np.arange(count) / per_octave)).astype(np.int64))
    grid = grid[grid < n]
    return np.append(grid, n)


def pov_prefix_curve(
    samples: np.ndarray, grid: Sequence[int], min_pair_count: int = 5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pair-of-values chi-square p-value for every prefix length in ``grid``.

    T = sum_k (n_2k - n_2k+1)^2 / (n_2k + n_2k+1) over pairs with at least
    ``min_pair_count`` samples. Under full LSB replacement with uniform message bits each
    term is asymptotically chi-square(1) given the pair total, so T ~ chi-square(df) with
    df = number of pairs used (Westfeld's paper uses df - 1). A high p-value means the
    prefix is consistent with embedding. Returns (p_values, statistics, dfs); prefixes
    with no usable pair get p = NaN.
    """
    samples = np.asarray(samples, dtype=np.uint8).ravel()
    grid = np.asarray(grid, dtype=np.int64)
    bounds = np.concatenate(([0], grid))
    segments = np.stack([
        np.bincount(samples[a:b], minlength=256) for a, b in zip(bounds[:-1], bounds[1:])
    ])
    hist = np.cumsum(segments, axis=0).astype(np.float64)        # (len(grid), 256)
    even, odd = hist[:, 0::2], hist[:, 1::2]
    total = even + odd
    used = total >= min_pair_count
    dfs = used.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(used, (even - odd) ** 2 / np.where(used, total, 1.0), 0.0)
    stats = terms.sum(axis=1)
    p_values = np.full(len(grid), np.nan)
    ok = dfs > 0
    p_values[ok] = chi2.sf(stats[ok], dfs[ok])
    stats = np.where(ok, stats, np.nan)
    return p_values, stats, dfs


def analyze_sequential_chi_square(
    image_input,
    alpha: float = 0.05,
    min_prefix: int = 64,
    per_octave: int = 4,
    min_pair_count: int = 5,
) -> dict:
    """
    Westfeld-style sequential chi-square over growing raster-order prefixes.

    Streams: all samples interleaved in pixel order (R, G, B of pixel 0, then pixel 1, ...)
    and each channel on its own. For each stream the largest prefix length L* with
    p(L*) >= ``alpha`` is the "largest prefix consistent with embedding" (0 if none).

    Score per stream = log(1 + L*) / log(1 + N) for a stream of N samples, so 0.5 means
    L* ~ sqrt(N); the detector score is the maximum over streams and ``flagged`` is
    score >= 0.5. ``estimated_payload`` is L* / N of the winning stream (fraction of that
    stream's LSBs), a sequential-embedding length estimate rather than a calibrated rate.
    """
    pixels = _load_pixels(image_input)
    h, w, c = pixels.shape
    flat = pixels.reshape(-1, c)

    streams = {"interleaved": flat.reshape(-1)} if c > 1 else {}
    names = "RGB" if c == 3 else "L"
    for ch in range(c):
        streams[names[ch]] = np.ascontiguousarray(flat[:, ch])

    per_stream = {}
    best_name, best_score = None, -1.0
    for name, samples in streams.items():
        n = samples.size
        grid = _prefix_grid(n, start=min_prefix, per_octave=per_octave)
        p_values, _, dfs = pov_prefix_curve(samples, grid, min_pair_count=min_pair_count)
        consistent = np.nan_to_num(p_values, nan=0.0) >= alpha
        largest = int(grid[consistent].max()) if consistent.any() else 0
        score = float(np.log1p(largest) / np.log1p(n)) if n > 0 else 0.0
        per_stream[name] = {
            "samples": int(n),
            "largest_consistent_prefix": largest,
            "score": round(score, 6),
            "p_value_first_prefix": None if np.isnan(p_values[0]) else float(p_values[0]),
            "max_p_value": float(np.nanmax(p_values)) if np.isfinite(p_values).any() else None,
            "prefix_grid": grid.tolist(),
            "p_values": [None if np.isnan(p) else float(p) for p in p_values],
            "dfs": dfs.tolist(),
        }
        if score > best_score:
            best_name, best_score = name, score

    best = per_stream[best_name]
    estimated = best["largest_consistent_prefix"] / best["samples"] if best["samples"] else 0.0
    return {
        "method": "sequential_chi_square",
        "score": round(max(best_score, 0.0), 6),
        "flagged": bool(best_score >= 0.5),
        "best_stream": best_name,
        "largest_consistent_prefix": best["largest_consistent_prefix"],
        "estimated_payload": float(estimated),
        "alpha": alpha,
        "streams": per_stream,
        "assumption": "sequential LSB replacement starting at the first raster-order sample; "
                      "null of the pair test assumes uniform message bits",
    }


# ---------------------------------------------------------------------------------------
# (b) Text structure of the leading LSB stream (order-aware)
# ---------------------------------------------------------------------------------------

def _kl_bernoulli(a: np.ndarray, b) -> np.ndarray:
    """KL(Bernoulli(a) || Bernoulli(b)) in nats, with 0 * log 0 = 0."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(a > 0, a * np.log(a / b), 0.0)
        t2 = np.where(a < 1, (1 - a) * np.log((1 - a) / (1 - b)), 0.0)
    return t1 + t2


def text_evidence(
    text_bytes: np.ndarray, window_bytes: np.ndarray, p0: float = P_NULL_PRINTABLE,
    tau: float = TEXT_DENSITY_MIN,
) -> np.ndarray:
    """
    log10 generalised likelihood ratio of "text-byte fraction >= tau" (text) against
    "fraction = p0" (uniform bytes), from ``text_bytes`` successes in ``window_bytes``.
    Fractions well below tau score 0 however long the window, so moderately structured
    LSB planes (fraction ~0.45) or sparse printable bytes in a periodic region are not
    mistaken for text.
    """
    x = np.asarray(text_bytes, dtype=np.float64)
    n = np.asarray(window_bytes, dtype=np.float64)
    theta = np.divide(x, n, out=np.zeros_like(x), where=n > 0)
    llr = n * (_kl_bernoulli(theta, p0) - _kl_bernoulli(theta, np.maximum(theta, tau)))
    llr = np.where((n > 0) & (theta > p0), llr, 0.0)
    return np.maximum(llr, 0.0) / np.log(10.0)


def _repeat_mask(bits: np.ndarray, lag: int) -> np.ndarray:
    """True where a bit equals the bit ``lag`` positions earlier (False for the first lag)."""
    same = np.zeros(bits.size, dtype=bool)
    if 0 < lag < bits.size:
        same[lag:] = bits[lag:] == bits[:-lag]
    return same


def analyze_prefix_lsb_text(
    image_input,
    max_pixels: int = 32768,
    prefix_bytes: Sequence[int] = DEFAULT_PREFIX_BYTES,
    start_bytes: Sequence[int] = DEFAULT_START_BYTES,
    evidence_half: float = 5.0,
) -> dict:
    """
    Test whether the LSB stream of the first ``max_pixels`` raster-order pixels is text.

    For every stream order (6 interleaved channel orders + each single channel), both bit
    packing orders and all 8 bit alignments, the stream is packed into bytes. A byte is a
    *text byte* if it is printable ASCII (plus TAB/LF/CR) and its 8 bits repeat neither the
    bits ``PERIOD_BITS`` earlier nor those one image row earlier (flat colours, dithers and
    row-repeated textures produce printable but periodic bytes). For each window of K
    bytes (K in ``prefix_bytes``) starting at byte s (s in ``start_bytes``: after an optional
    short binary header, or deeper in the prefix), the x text bytes give E = log10 GLR of "text fraction >= 0.7" against
    "uniform bytes" (``text_evidence``), maximised over all windows.

    Score = E / (E + evidence_half), so score >= 0.5 (``flagged``) iff E >= evidence_half.
    Order-aware by design: it assumes sequential embedding from pixel (0, 0) and a
    text-like payload. The default 32,768 pixels (64 rows of a 512-px image) and the deeper
    window starts reach past long runs of one repeated character that some script payloads
    start with.
    """
    pixels = _load_pixels(image_input)
    h, w, c = pixels.shape
    n_pixels = min(max_pixels, h * w)
    lsb = pixels.reshape(-1, c)[:n_pixels] & 1

    combos = []          # (stream, bitorder, offset)
    windows = []         # per combo: (starts, lengths)
    x_rows, n_rows = [], []
    for name, order in _stream_orders(c).items():
        bits = lsb[:, order].reshape(-1)
        repeated = _repeat_mask(bits, PERIOD_BITS) | _repeat_mask(bits, w * len(order))
        # fresh[j] = number of non-repeated bits in bits[j:j+8]; a byte is novel if any.
        cum_fresh = np.concatenate(([0], np.cumsum(~repeated)))
        fresh = cum_fresh[8:] - cum_fresh[:-8]
        for offset in range(8):
            usable = (bits.size - offset) // 8
            if usable < 1:
                continue
            span = slice(offset, offset + usable * 8)
            novel = fresh[offset: offset + usable * 8: 8] > 0
            cum_n = np.concatenate(([0], np.cumsum(novel)))
            starts, lengths = [], []
            for s0 in start_bytes:
                ks = [k for k in prefix_bytes if s0 + k <= usable]
                if not ks and s0 == 0:
                    ks = [usable]
                starts.extend([s0] * len(ks))
                lengths.extend(ks)
            if not lengths:
                continue
            starts = np.array(starts)
            ends = starts + np.array(lengths)
            for bitorder in ("big", "little"):
                stream_bytes = np.packbits(bits[span], bitorder=bitorder)
                cum_x = np.concatenate(([0], np.cumsum(_PRINTABLE[stream_bytes] & novel)))
                combos.append((name, bitorder, offset))
                windows.append((starts, ends - starts))
                x_rows.append(cum_x[ends] - cum_x[starts])
                n_rows.append(cum_n[ends] - cum_n[starts])

    if not combos:
        return {
            "method": "prefix_lsb_text", "score": 0.0, "flagged": False, "evidence": 0.0,
            "num_tests": 0, "inspected_pixels": int(n_pixels), "best": None,
            "estimated_payload": None,
        }

    successes = np.concatenate(x_rows)
    novel_counts = np.concatenate(n_rows)
    all_starts = np.concatenate([w_[0] for w_ in windows])
    lengths = np.concatenate([w_[1] for w_ in windows])
    evidence = text_evidence(successes, lengths)
    best_idx = int(np.argmax(evidence))
    best_evidence = float(evidence[best_idx])

    # Map the flat index back to its (stream, bitorder, offset).
    sizes = np.cumsum([len(r) for r in x_rows])
    name, bitorder, offset = combos[int(np.searchsorted(sizes, best_idx, side="right"))]
    x_best, n_best = int(successes[best_idx]), int(novel_counts[best_idx])

    score = best_evidence / (best_evidence + evidence_half)
    return {
        "method": "prefix_lsb_text",
        "score": round(float(score), 6),
        "flagged": bool(best_evidence >= evidence_half),
        "evidence": round(best_evidence, 4),
        "num_tests": int(lengths.size),
        "inspected_pixels": int(n_pixels),
        "best": {
            "stream": name,
            "bit_order": "msb_first" if bitorder == "big" else "lsb_first",
            "bit_offset": offset,
            "start_byte": int(all_starts[best_idx]),
            "window_bytes": int(lengths[best_idx]),
            "novel_bytes": n_best,
            "text_bytes": x_best,
            "text_fraction": round(x_best / int(lengths[best_idx]), 4),
        },
        "estimated_payload": None,
        "assumption": "sequential LSB replacement from pixel (0,0) in raster order with a "
                      "text-like payload; not a general steganalysis method",
    }
