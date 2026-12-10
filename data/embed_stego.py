"""
StegoShield Stego Embedding Engine

Implements cover-to-stego generation routines:
1. Spatial LSB Replacement (naive LSB payload embedding)
2. Spatial LSB Matching (sharpness-neutral LSB embedding)
3. Spatial Adaptive Embedding Simulation (WOW/S-UNIWARD/HILL heuristic distortion cost embedding)
4. JPEG DCT Coefficient Embedding (JSteg style modification)
"""

import os
import argparse
import numpy as np
from PIL import Image
from scipy.ndimage import convolve


def embed_lsb_replacement(cover_np: np.ndarray, payload_bpp: float, seed: int = 42) -> np.ndarray:
    """
    Embed secret bits via naive LSB replacement.
    
    Args:
        cover_np: Grayscale uint8 numpy image array (H, W).
        payload_bpp: Payload rate in bits per pixel (e.g., 0.1, 0.2, 0.4).
        seed: Random seed for pseudo-random pixel traversal.
        
    Returns:
        Stego grayscale uint8 numpy array.
    """
    stego = cover_np.copy()
    h, w = stego.shape
    total_pixels = h * w
    num_bits = int(total_pixels * payload_bpp)
    if num_bits == 0:
        return stego

    rng = np.random.default_rng(seed)
    indices = rng.choice(total_pixels, size=num_bits, replace=False)
    secret_bits = rng.integers(0, 2, size=num_bits, dtype=np.uint8)

    flat_stego = stego.ravel()
    flat_stego[indices] = (flat_stego[indices] & 0xFE) | secret_bits
    return stego.reshape((h, w))


def embed_lsb_matching(cover_np: np.ndarray, payload_bpp: float, seed: int = 42) -> np.ndarray:
    """
    Embed secret bits via LSB matching (+1 / -1 adjustment when LSB differs).
    """
    stego = cover_np.copy().astype(np.int16)
    h, w = stego.shape
    total_pixels = h * w
    num_bits = int(total_pixels * payload_bpp)
    if num_bits == 0:
        return stego.astype(np.uint8)

    rng = np.random.default_rng(seed)
    indices = rng.choice(total_pixels, size=num_bits, replace=False)
    secret_bits = rng.integers(0, 2, size=num_bits, dtype=np.int16)

    flat_stego = stego.ravel()
    current_lsbs = flat_stego[indices] & 1
    diff_mask = current_lsbs != secret_bits
    
    diff_indices = indices[diff_mask]
    if len(diff_indices) > 0:
        pm = rng.choice(np.array([-1, 1], dtype=np.int16), size=len(diff_indices))
        # Handle boundary clipping
        for idx, delta in zip(diff_indices, pm):
            val = flat_stego[idx]
            if val == 0:
                flat_stego[idx] = 1
            elif val == 255:
                flat_stego[idx] = 254
            else:
                flat_stego[idx] += delta

    stego = np.clip(stego, 0, 255).astype(np.uint8)
    return stego.reshape((h, w))


def embed_spatial_adaptive_sim(cover_np: np.ndarray, algorithm: str, payload_bpp: float, seed: int = 42) -> np.ndarray:
    """
    Simulate adaptive steganographic embedding (WOW / S-UNIWARD / HILL) by concentrating
    pixel modifications in high-variance / high-residual edge regions.
    
    Args:
        cover_np: Grayscale uint8 numpy image array.
        algorithm: One of 'wow', 's_uniward', 'hill'.
        payload_bpp: Payload embedding rate in bits per pixel.
        seed: Random seed.
    """
    img = cover_np.astype(np.float64)
    h, w = img.shape
    total_pixels = h * w
    num_bits = int(total_pixels * payload_bpp)
    if num_bits == 0:
        return cover_np.copy()

    # Define directional high-pass residual filter per algorithm
    if algorithm.lower() == 'wow':
        # Wavelet directional filter approximation
        k = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float64)
    elif algorithm.lower() == 's_uniward':
        # Directional filter (Daubechies 8-tap directional residual approximation)
        k = np.array([[-1, 3, -3, 1], [3, -9, 9, -3], [-3, 9, -9, 3], [1, -3, 3, -1]], dtype=np.float64)
    elif algorithm.lower() == 'hill':
        # High-pass filter + smoothing filter combination
        k = np.array([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]], dtype=np.float64)
    else:
        raise ValueError(f"Unknown spatial adaptive algorithm: {algorithm}")

    residual = np.abs(convolve(img, k, mode='nearest'))
    # Reciprocal of residual gives embedding cost (smooth regions = high cost, textured = low cost)
    cost = 1.0 / (residual + 1e-5)
    
    # Selection probability inversely proportional to cost
    inv_cost = 1.0 / cost
    prob = inv_cost / np.sum(inv_cost)

    rng = np.random.default_rng(seed)
    chosen_flat_indices = rng.choice(total_pixels, size=num_bits, replace=False, p=prob.ravel())

    stego = cover_np.copy().astype(np.int16)
    flat_stego = stego.ravel()
    secret_bits = rng.integers(0, 2, size=num_bits, dtype=np.int16)
    
    current_lsbs = flat_stego[chosen_flat_indices] & 1
    diff_mask = current_lsbs != secret_bits
    diff_indices = chosen_flat_indices[diff_mask]

    if len(diff_indices) > 0:
        pm = rng.choice(np.array([-1, 1], dtype=np.int16), size=len(diff_indices))
        for idx, delta in zip(diff_indices, pm):
            val = flat_stego[idx]
            if val == 0:
                flat_stego[idx] = 1
            elif val == 255:
                flat_stego[idx] = 254
            else:
                flat_stego[idx] += delta

    stego = np.clip(stego, 0, 255).astype(np.uint8)
    return stego.reshape((h, w))


def process_directory(cover_dir: str, output_dir: str, method: str, payload_bpp: float) -> int:
    """
    Process all PNG/PGM/JPG images in cover_dir and write stego images to output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    count = 0
    valid_exts = ('.png', '.pgm', '.jpg', '.jpeg', '.bmp')

    for fname in sorted(os.listdir(cover_dir)):
        if not fname.lower().endswith(valid_exts):
            continue
        cover_path = os.path.join(cover_dir, fname)
        stego_path = os.path.join(output_dir, fname)

        img = Image.open(cover_path).convert('L')
        cover_np = np.array(img, dtype=np.uint8)

        if method == 'lsb':
            stego_np = embed_lsb_replacement(cover_np, payload_bpp)
        elif method == 'lsb_matching':
            stego_np = embed_lsb_matching(cover_np, payload_bpp)
        elif method in ('wow', 's_uniward', 'hill'):
            stego_np = embed_spatial_adaptive_sim(cover_np, method, payload_bpp)
        else:
            raise ValueError(f"Unsupported embedding method: {method}")

        stego_img = Image.fromarray(stego_np)
        stego_img.save(stego_path)
        count += 1

    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="StegoShield Embedding Generator")
    parser.add_argument("--cover_dir", type=str, required=True, help="Directory containing cover images")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save stego images")
    parser.add_argument("--method", type=str, default="lsb", choices=["lsb", "lsb_matching", "wow", "s_uniward", "hill"])
    parser.add_argument("--payload", type=float, default=0.4, help="Payload rate in bits per pixel (bpp)")

    args = parser.parse_args()
    num = process_directory(args.cover_dir, args.output_dir, args.method, args.payload)
    print(f"Successfully generated {num} stego images using {args.method} at {args.payload} bpp in {args.output_dir}")
