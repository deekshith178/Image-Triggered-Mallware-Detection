"""
Regular-Singular (RS) Steganalysis Module (Fridrich et al., 2001)

Detects LSB replacement steganography and estimates hidden message length p using RS groups.
"""

import numpy as np
from PIL import Image


def _flip_pos(x: np.ndarray) -> np.ndarray:
    """Positive LSB flip F_1: x -> x ^ 1."""
    return x ^ 1


def _flip_neg(x: np.ndarray) -> np.ndarray:
    """Negative LSB flip F_-1: 0<-1, 1->2, 2->1, 3->4, etc."""
    x_int = x.astype(np.int16)
    odd_mask = (x_int % 2 != 0)
    res = np.where(odd_mask, x_int + 1, x_int - 1)
    return np.clip(res, 0, 255).astype(np.uint8)


def _variation(blocks: np.ndarray) -> np.ndarray:
    """Compute variation function f(G) = sum(|x_{i+1} - x_i|) along axis 1."""
    diffs = np.abs(blocks[:, 1:].astype(np.int16) - blocks[:, :-1].astype(np.int16))
    return np.sum(diffs, axis=1)


def analyze_rs(image_input, block_size: int = 4) -> dict:
    """
    Perform RS Analysis on a grayscale image to estimate hidden payload fraction p.
    
    Args:
        image_input: File path (str) or numpy ndarray (H, W) of grayscale pixel values.
        block_size: Size of pixel group (default 4).
        
    Returns:
        dict: {
            "method": "rs_analysis",
            "estimated_payload": float,
            "R_m": float,
            "S_m": float,
            "R_neg_m": float,
            "S_neg_m": float,
            "flagged": bool
        }
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert('L')
        pixels = np.array(img, dtype=np.uint8)
    elif isinstance(image_input, np.ndarray):
        pixels = image_input.astype(np.uint8)
    else:
        raise TypeError("image_input must be a file path string or numpy ndarray")

    # Reshape image into non-overlapping horizontal blocks of block_size
    h, w = pixels.shape
    num_blocks = (w // block_size) * h
    if num_blocks == 0:
        return {
            "method": "rs_analysis",
            "estimated_payload": 0.0,
            "R_m": 0.0, "S_m": 0.0, "R_neg_m": 0.0, "S_neg_m": 0.0,
            "flagged": False
        }

    blocks = pixels[:, :(w // block_size) * block_size].reshape((num_blocks, block_size))
    
    # Mask M = [0, 1, 1, 0]
    mask_pos = np.array([0, 1, 1, 0][:block_size], dtype=np.int8)
    mask_neg = -mask_pos

    # 1. Base variation f(G)
    f_base = _variation(blocks)

    # 2. Positive mask M variation f(F_M(G))
    blocks_m = blocks.copy()
    for idx, m_val in enumerate(mask_pos):
        if m_val == 1:
            blocks_m[:, idx] = _flip_pos(blocks_m[:, idx])
        elif m_val == -1:
            blocks_m[:, idx] = _flip_neg(blocks_m[:, idx])
    f_m = _variation(blocks_m)

    # 3. Negative mask -M variation f(F_-M(G))
    blocks_neg_m = blocks.copy()
    for idx, m_val in enumerate(mask_neg):
        if m_val == 1:
            blocks_neg_m[:, idx] = _flip_pos(blocks_neg_m[:, idx])
        elif m_val == -1:
            blocks_neg_m[:, idx] = _flip_neg(blocks_neg_m[:, idx])
    f_neg_m = _variation(blocks_neg_m)

    # Calculate counts R_m, S_m, R_-m, S_-m
    R_m = np.sum(f_m > f_base) / float(num_blocks)
    S_m = np.sum(f_m < f_base) / float(num_blocks)
    R_neg_m = np.sum(f_neg_m > f_base) / float(num_blocks)
    S_neg_m = np.sum(f_neg_m < f_base) / float(num_blocks)

    # 4. Inverted LSB blocks G' (apply F_1 to all pixels)
    blocks_prime = _flip_pos(blocks)
    f_base_prime = _variation(blocks_prime)

    blocks_prime_m = blocks_prime.copy()
    for idx, m_val in enumerate(mask_pos):
        if m_val == 1:
            blocks_prime_m[:, idx] = _flip_pos(blocks_prime_m[:, idx])
        elif m_val == -1:
            blocks_prime_m[:, idx] = _flip_neg(blocks_prime_m[:, idx])
    f_prime_m = _variation(blocks_prime_m)

    blocks_prime_neg_m = blocks_prime.copy()
    for idx, m_val in enumerate(mask_neg):
        if m_val == 1:
            blocks_prime_neg_m[:, idx] = _flip_pos(blocks_prime_neg_m[:, idx])
        elif m_val == -1:
            blocks_prime_neg_m[:, idx] = _flip_neg(blocks_prime_neg_m[:, idx])
    f_prime_neg_m = _variation(blocks_prime_neg_m)

    R_prime_m = np.sum(f_prime_m > f_base_prime) / float(num_blocks)
    S_prime_m = np.sum(f_prime_m < f_base_prime) / float(num_blocks)
    R_prime_neg_m = np.sum(f_prime_neg_m > f_base_prime) / float(num_blocks)
    S_prime_neg_m = np.sum(f_prime_neg_m < f_base_prime) / float(num_blocks)

    # Solve RS quadratic equation: a x^2 + b x + c = 0
    # Reference: Fridrich et al., 2001: d0 = R_m - S_m, d_neg0 = R_-m - S_-m, d1 = R'_m - S'_m, d_neg1 = R'_-m - S'_-m
    d0 = R_m - S_m
    d0_neg = R_neg_m - S_neg_m
    d1 = R_prime_m - S_prime_m
    d1_neg = R_prime_neg_m - S_prime_neg_m

    a = 2.0 * (d1 + d0)
    # Fridrich et al. (2001) give the middle coefficient as  d_-0 - d_-1 - d1 - 3*d0.
    # This read  d1_neg - d0_neg - d1 - 3*d0  — the first two terms transposed, inverting
    # the sign of that sub-expression and biasing every estimate upward (it reported 0.654
    # for a fixture embedded at 0.40 bpp). `a` and `c` below match the paper exactly under
    # the same variable mapping, which is what rules out the benign explanation that this
    # module simply names d_-0/d_-1 the other way round: if it did, `c = d0 - d0_neg` would
    # be wrong too. Verify with `python tools/rs_bias_check.py`.
    b = d0_neg - d1_neg - d1 - 3.0 * d0
    c = d0 - d0_neg

    estimated_p = 0.0
    if abs(a) < 1e-7:
        if abs(b) > 1e-7:
            x_sol = -c / b
            estimated_p = x_sol / (x_sol - 0.5) if abs(x_sol - 0.5) > 1e-7 else 0.0
    else:
        discriminant = b**2 - 4.0 * a * c
        if discriminant >= 0:
            sqrt_disc = np.sqrt(discriminant)
            r1 = (-b + sqrt_disc) / (2.0 * a)
            r2 = (-b - sqrt_disc) / (2.0 * a)
            # Pick the root with smaller absolute value (closer to 0)
            r = r1 if abs(r1) < abs(r2) else r2
            if abs(r - 0.5) > 1e-7:
                estimated_p = r / (r - 0.5)

    # Negative estimated_p indicates natural cover image noise (d0 < d_neg0), NOT stego payload.
    # Therefore, true estimated payload is max(0.0, estimated_p) clipped to 1.0.
    estimated_payload = float(np.clip(estimated_p, 0.0, 1.0))
    flagged = bool(estimated_payload > 0.05)

    return {
        "method": "rs_analysis",
        "estimated_payload": estimated_payload,
        "R_m": float(R_m),
        "S_m": float(S_m),
        "R_neg_m": float(R_neg_m),
        "S_neg_m": float(S_neg_m),
        "flagged": flagged
    }
