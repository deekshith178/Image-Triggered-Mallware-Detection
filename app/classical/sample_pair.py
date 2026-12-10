"""
Sample Pair Analysis (SPA) Module (Dumitrescu et al., 2003)

Detects LSB replacement steganography by counting sample pair state transitions (P, X, Y, Z, W).
"""

import numpy as np
from PIL import Image


def analyze_spa(image_input) -> dict:
    """
    Perform Sample Pair Analysis (SPA) on a grayscale image to estimate hidden payload rate p.
    
    Args:
        image_input: File path (str) or numpy ndarray (H, W) of grayscale pixel values.
        
    Returns:
        dict: {
            "method": "sample_pair",
            "estimated_payload": float,
            "P_count": int,
            "X_count": int,
            "Y_count": int,
            "Z_count": int,
            "W_count": int,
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

    # Form adjacent horizontal sample pairs (u, v)
    u = pixels[:, :-1].ravel().astype(np.int16)
    v = pixels[:, 1:].ravel().astype(np.int16)

    if len(u) == 0:
        return {
            "method": "sample_pair",
            "estimated_payload": 0.0,
            "P_count": 0, "X_count": 0, "Y_count": 0, "Z_count": 0, "W_count": 0,
            "flagged": False
        }

    # Higher bits k, m and LSBs a, b
    k = u >> 1
    m = v >> 1
    a = u & 1
    b = v & 1

    # Classify pairs into P, X, Y, Z, W sets
    same_group = (k == m)
    same_lsb = (a == b)

    # P: k == m and a == b
    P_count = int(np.sum(same_group & same_lsb))
    # X: k == m and a != b
    X_count = int(np.sum(same_group & (~same_lsb)))
    # Y: k != m and a == b
    Y_count = int(np.sum((~same_group) & same_lsb))
    # Z: k != m and a != b
    z_mask = (~same_group) & (~same_lsb)
    Z_count = int(np.sum(z_mask))

    # W: subset of Z where (u ^ 1) >> 1 != (v ^ 1) >> 1
    u_flipped = u ^ 1
    v_flipped = v ^ 1
    k_flip = u_flipped >> 1
    m_flip = v_flipped >> 1
    W_count = int(np.sum(z_mask & (k_flip != m_flip)))

    # Dumitrescu SPA formulation:
    # a_coeff * p^2 + b_coeff * p + c_coeff = 0
    a_coeff = 0.5 * float(Y_count + W_count - X_count - Z_count)
    b_coeff = float(2 * X_count - Y_count - W_count)
    c_coeff = float(X_count - Y_count) if X_count > Y_count else 0.0

    estimated_p = 0.0

    if abs(a_coeff) < 1e-5:
        if abs(b_coeff) > 1e-5 and c_coeff > 0:
            estimated_p = -c_coeff / b_coeff
    else:
        discriminant = b_coeff**2 - 4.0 * a_coeff * c_coeff
        if discriminant >= 0 and c_coeff > 0:
            sqrt_disc = np.sqrt(discriminant)
            r1 = (-b_coeff + sqrt_disc) / (2.0 * a_coeff)
            r2 = (-b_coeff - sqrt_disc) / (2.0 * a_coeff)
            
            valid_roots = [r for r in [r1, r2] if 0.0 <= r <= 1.0]
            if valid_roots:
                estimated_p = min(valid_roots)

    estimated_payload = float(np.clip(abs(estimated_p), 0.0, 1.0))
    flagged = bool(estimated_payload > 0.05)

    return {
        "method": "sample_pair",
        "estimated_payload": estimated_payload,
        "P_count": P_count,
        "X_count": X_count,
        "Y_count": Y_count,
        "Z_count": Z_count,
        "W_count": W_count,
        "flagged": flagged
    }
