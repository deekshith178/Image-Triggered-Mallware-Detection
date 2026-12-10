"""
Chi-Square Attack Module (Westfeld & Pfitzmann, 1999)

Detects LSB replacement steganography by analyzing statistical symmetry in Pairs of Values (PoVs)
across cumulative image windows.
"""

import numpy as np
from PIL import Image
from scipy.stats import chi2


def analyze_chi_square(image_input, num_windows: int = 10) -> dict:
    """
    Perform Westfeld & Pfitzmann Chi-square attack on a grayscale image across cumulative windows.
    
    Args:
        image_input: File path (str) or numpy ndarray (H, W) of grayscale pixel values.
        num_windows: Number of cumulative blocks to sample (default 10).
        
    Returns:
        dict: {
            "method": "chi_square",
            "p_value": float,
            "chi2_stat": float,
            "degrees_of_freedom": int,
            "estimated_payload": float,
            "flagged": bool
        }
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert('L')
        pixels = np.array(img, dtype=np.uint8).ravel()
    elif isinstance(image_input, np.ndarray):
        pixels = image_input.ravel().astype(np.uint8)
    else:
        raise TypeError("image_input must be a file path string or numpy ndarray")

    total_pixels = len(pixels)
    if total_pixels == 0:
        return {
            "method": "chi_square",
            "p_value": 0.0,
            "chi2_stat": 0.0,
            "degrees_of_freedom": 0,
            "estimated_payload": 0.0,
            "flagged": False
        }

    window_size = total_pixels // num_windows
    p_values = []
    chi2_stats = []
    dfs = []

    for i in range(1, num_windows + 1):
        sub_pixels = pixels[: i * window_size]
        counts = np.bincount(sub_pixels, minlength=256)
        
        even_c = counts[0::2].astype(np.float64)
        odd_c = counts[1::2].astype(np.float64)
        
        valid = (even_c + odd_c) > 0
        if np.sum(valid) <= 1:
            continue

        e_val = even_c[valid]
        o_val = odd_c[valid]
        total_pair = e_val + o_val

        # Chi-square statistic: sum((h_2k - h_2k+1)^2 / (h_2k + h_2k+1))
        chi2_val = float(np.sum(((e_val - o_val) ** 2) / total_pair))
        df = int(np.sum(valid) - 1)
        p_val = float(chi2.sf(chi2_val, df))

        p_values.append(p_val)
        chi2_stats.append(chi2_val)
        dfs.append(df)

    if not p_values:
        max_p = 0.0
        final_chi = 0.0
        final_df = 0
    else:
        max_p = float(np.max(p_values))
        final_chi = float(chi2_stats[-1])
        final_df = int(dfs[-1])

    flagged = bool(max_p > 0.5)
    est_payload = float(np.clip(max_p, 0.0, 1.0))

    return {
        "method": "chi_square",
        "p_value": max_p,
        "chi2_stat": final_chi,
        "degrees_of_freedom": final_df,
        "estimated_payload": est_payload,
        "flagged": flagged
    }
