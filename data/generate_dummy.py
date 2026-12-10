"""
StegoShield Synthetic Dataset Generator

Generates a miniature synthetic dataset of 512x512 grayscale cover images and derived stego
variants (LSB, LSB matching, WOW, S-UNIWARD) to enable full pipeline verification.
"""

import os
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

# Ensure app and data modules are importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.embed_stego import (
    embed_lsb_replacement,
    embed_lsb_matching,
    embed_spatial_adaptive_sim,
)
from data.split_dataset import perform_dataset_split
from data.verify_dataset import verify_and_report


def generate_synthetic_dataset(
    output_raw_dir: str = "data/raw/synthetic",
    num_covers: int = 20,
    img_size: int = 512,
    seed: int = 42
):
    """
    Generates synthetic cover images and corresponding stego variants.
    """
    covers_dir = os.path.join(output_raw_dir, "covers")
    stego_lsb_dir = os.path.join(output_raw_dir, "stego", "lsb_0.4")
    stego_matching_dir = os.path.join(output_raw_dir, "stego", "lsb_matching_0.4")
    stego_wow_dir = os.path.join(output_raw_dir, "stego", "wow_0.4")
    stego_suniward_dir = os.path.join(output_raw_dir, "stego", "s_uniward_0.4")

    for d in [covers_dir, stego_lsb_dir, stego_matching_dir, stego_wow_dir, stego_suniward_dir]:
        os.makedirs(d, exist_ok=True)

    rng = np.random.default_rng(seed)

    print(f"Generating {num_covers} synthetic cover images and stego variants ({img_size}x{img_size})...")

    for i in range(1, num_covers + 1):
        cover_id = f"cover_{i:04d}"
        
        # Generate synthetic texture image with natural spatial correlation (sine grid + smoothed texture)
        x = np.linspace(0, 4 * np.pi, img_size)
        y = np.linspace(0, 4 * np.pi, img_size)
        xx, yy = np.meshgrid(x, y)
        raw_noise = rng.normal(0, 12, size=(img_size, img_size))
        smooth_noise = gaussian_filter(raw_noise, sigma=1.2)
        pattern = 127 + 55 * np.sin(xx) * np.cos(yy) + smooth_noise
        cover_np = np.clip(pattern, 0, 255).astype(np.uint8)

        # Save cover image
        cover_path = os.path.join(covers_dir, f"{cover_id}.png")
        Image.fromarray(cover_np).save(cover_path)

        # Generate stego variants
        stego_lsb = embed_lsb_replacement(cover_np, payload_bpp=0.4, seed=seed + i)
        stego_matching = embed_lsb_matching(cover_np, payload_bpp=0.4, seed=seed + i)
        stego_wow = embed_spatial_adaptive_sim(cover_np, algorithm="wow", payload_bpp=0.4, seed=seed + i)
        stego_suniward = embed_spatial_adaptive_sim(cover_np, algorithm="s_uniward", payload_bpp=0.4, seed=seed + i)

        Image.fromarray(stego_lsb).save(os.path.join(stego_lsb_dir, f"{cover_id}.png"))
        Image.fromarray(stego_matching).save(os.path.join(stego_matching_dir, f"{cover_id}.png"))
        Image.fromarray(stego_wow).save(os.path.join(stego_wow_dir, f"{cover_id}.png"))
        Image.fromarray(stego_suniward).save(os.path.join(stego_suniward_dir, f"{cover_id}.png"))

    total_generated = num_covers * 5  # 1 cover + 4 stego algorithms per cover
    print(f"Synthetic dataset generation complete: {num_covers} covers -> {total_generated} total images.")
    return total_generated


if __name__ == '__main__':
    raw_dir = "data/raw/synthetic"
    processed_dir = "data/processed"
    generate_synthetic_dataset(output_raw_dir=raw_dir, num_covers=20)
    perform_dataset_split(raw_dir=raw_dir, output_dir=processed_dir, train_ratio=0.40, val_ratio=0.10, test_ratio=0.50)
    verify_and_report(manifest_dir=processed_dir)
