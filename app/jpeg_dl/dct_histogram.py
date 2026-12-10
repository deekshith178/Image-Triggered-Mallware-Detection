"""
JPEG DCT Coefficient Histogram Steganalysis Module

Performs 8x8 block 2D Discrete Cosine Transform (DCT) coefficient extraction
and DCT Chi-Square PoV analysis for JSteg / F5 JPEG domain steganography detection.
"""

import numpy as np
from PIL import Image
from scipy.fftpack import dct
from scipy.stats import chi2


def extract_dct_coefficients(image_input, block_size: int = 8) -> np.ndarray:
    """
    Compute 2D 8x8 block Discrete Cosine Transform (DCT) coefficients for an image.
    
    Args:
        image_input: File path (str) or numpy uint8 ndarray (H, W).
        block_size: Size of square DCT block (default 8).
        
    Returns:
        numpy ndarray of shape (H, W) containing 2D 8x8 block DCT coefficients.
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert('L')
        pixels = np.array(img, dtype=np.float32)
    elif isinstance(image_input, np.ndarray):
        pixels = image_input.astype(np.float32)
    else:
        raise TypeError("image_input must be a file path string or numpy ndarray")

    h, w = pixels.shape
    h_blocks = h // block_size
    w_blocks = w // block_size

    if h_blocks == 0 or w_blocks == 0:
        return np.zeros((0, 0), dtype=np.float32)

    cropped = pixels[: h_blocks * block_size, : w_blocks * block_size] - 128.0
    dct_coeffs = np.zeros_like(cropped, dtype=np.float32)

    for i in range(h_blocks):
        for j in range(w_blocks):
            block = cropped[i * block_size : (i + 1) * block_size, j * block_size : (j + 1) * block_size]
            # 2D DCT using ortho normalization
            block_dct = dct(dct(block.T, norm='ortho').T, norm='ortho')
            dct_coeffs[i * block_size : (i + 1) * block_size, j * block_size : (j + 1) * block_size] = block_dct

    return dct_coeffs


def analyze_dct_histogram(image_input, block_size: int = 8) -> dict:
    """
    Analyze quantized 8x8 block AC DCT coefficients for JSteg-style LSB pair equalization.
    
    Args:
        image_input: File path or numpy uint8 ndarray.
        block_size: DCT block size (8).
        
    Returns:
        dict: {
            "method": "dct_histogram",
            "p_value": float,
            "chi2_stat": float,
            "degrees_of_freedom": int,
            "estimated_payload": float,
            "flagged": bool
        }
    """
    dct_coeffs = extract_dct_coefficients(image_input, block_size=block_size)
    if dct_coeffs.size == 0:
        return {
            "method": "dct_histogram",
            "p_value": 0.0,
            "chi2_stat": 0.0,
            "degrees_of_freedom": 0,
            "estimated_payload": 0.0,
            "flagged": False
        }

    # Quantize DCT coefficients to integer values
    q_dct = np.round(dct_coeffs).astype(int)

    # Exclude DC coefficient (position 0,0 in each 8x8 block) and zero coefficients
    h_blocks = q_dct.shape[0] // block_size
    w_blocks = q_dct.shape[1] // block_size

    ac_mask = np.ones((block_size, block_size), dtype=bool)
    ac_mask[0, 0] = False  # Exclude DC

    ac_coeffs = []
    for i in range(h_blocks):
        for j in range(w_blocks):
            block = q_dct[i * block_size : (i + 1) * block_size, j * block_size : (j + 1) * block_size]
            ac_block = block[ac_mask]
            # Keep non-zero, non-unit coefficients (|c| > 1) per JSteg embedding rules
            ac_valid = ac_block[(ac_block != 0) & (ac_block != 1) & (ac_block != -1)]
            ac_coeffs.extend(ac_valid)

    ac_coeffs = np.array(ac_coeffs, dtype=int)
    if len(ac_coeffs) < 50:
        return {
            "method": "dct_histogram",
            "p_value": 0.0,
            "chi2_stat": 0.0,
            "degrees_of_freedom": 0,
            "estimated_payload": 0.0,
            "flagged": False
        }

    # Map AC coefficients to positive range [0, 255]
    ac_shifted = np.clip(ac_coeffs + 128, 0, 255)
    counts = np.bincount(ac_shifted, minlength=256)

    even_c = counts[0::2].astype(np.float64)
    odd_c = counts[1::2].astype(np.float64)

    valid = (even_c + odd_c) > 0
    if np.sum(valid) <= 1:
        return {
            "method": "dct_histogram",
            "p_value": 0.0,
            "chi2_stat": 0.0,
            "degrees_of_freedom": 0,
            "estimated_payload": 0.0,
            "flagged": False
        }

    e_val = even_c[valid]
    o_val = odd_c[valid]
    total_pair = e_val + o_val

    chi2_val = float(np.sum(((e_val - o_val) ** 2) / total_pair))
    df = int(np.sum(valid) - 1)
    
    # Upper-tail p-value
    p_val = float(chi2.sf(chi2_val, df))
    flagged = bool(p_val > 0.5)

    return {
        "method": "dct_histogram",
        "p_value": p_val,
        "chi2_stat": chi2_val,
        "degrees_of_freedom": df,
        "estimated_payload": float(np.clip(p_val, 0.0, 1.0)),
        "flagged": flagged
    }
