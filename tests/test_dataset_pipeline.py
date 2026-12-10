import os
import shutil
import numpy as np
import pytest
from PIL import Image

from data.embed_stego import (
    embed_lsb_replacement,
    embed_lsb_matching,
    embed_spatial_adaptive_sim,
)
from data.split_dataset import perform_dataset_split, extract_cover_id
from data.verify_dataset import verify_and_report
from data.generate_dummy import generate_synthetic_dataset


def test_lsb_replacement_modifications():
    """Verify that LSB replacement alters pixel LSBs as expected."""
    cover = np.full((64, 64), 100, dtype=np.uint8)  # all even LSB (0)
    stego = embed_lsb_replacement(cover, payload_bpp=0.4, seed=123)
    
    diff_pixels = np.sum(cover != stego)
    expected_approx_bits = int(64 * 64 * 0.4)
    assert diff_pixels > 0
    assert abs(diff_pixels - (expected_approx_bits / 2)) < 150  # half bits flip on average


def test_lsb_matching_bounds():
    """Verify that LSB matching keeps pixel modifications strictly within +-1 step and within uint8 bounds [0, 255]."""
    cover = np.random.randint(0, 256, size=(64, 64), dtype=np.uint8)
    stego = embed_lsb_matching(cover, payload_bpp=0.4, seed=456)

    diff = np.abs(stego.astype(int) - cover.astype(int))
    assert np.max(diff) <= 1, "LSB matching exceeded maximum pixel step change of +-1"
    assert np.min(stego) >= 0 and np.max(stego) <= 255


def test_spatial_adaptive_sim():
    """Verify spatial adaptive embedding generates valid stego output without throwing errors."""
    cover = np.random.randint(0, 256, size=(64, 64), dtype=np.uint8)
    for algo in ['wow', 's_uniward', 'hill']:
        stego = embed_spatial_adaptive_sim(cover, algorithm=algo, payload_bpp=0.4, seed=789)
        assert stego.shape == cover.shape
        assert stego.dtype == np.uint8


def test_cover_id_extraction():
    """Verify root cover ID extraction ignores algorithm/stego suffixes."""
    assert extract_cover_id("cover_0001.png") == "cover_0001"
    assert extract_cover_id("100.jpg") == "100"
    assert extract_cover_id("cover_0001_stego_lsb_0.4.png") == "cover_0001"
    assert extract_cover_id("cover_0001_wow_0.2.png") == "cover_0001"


def test_full_dataset_pipeline_execution(tmp_path):
    """End-to-end integration test of dataset generation, splitting, and verification."""
    raw_dir = os.path.join(tmp_path, "raw")
    processed_dir = os.path.join(tmp_path, "processed")

    # 1. Generate 10 synthetic covers + stego variants
    total_imgs = generate_synthetic_dataset(output_raw_dir=raw_dir, num_covers=10, img_size=64, seed=999)
    assert total_imgs == 50  # 10 covers * 5 variants

    # 2. Split dataset into train/val/test
    counts = perform_dataset_split(raw_dir=raw_dir, output_dir=processed_dir, train_ratio=0.40, val_ratio=0.10, test_ratio=0.50, seed=42)
    assert counts['train'] + counts['val'] + counts['test'] == 50

    # 3. Verify zero leakage and correct counts
    report = verify_and_report(manifest_dir=processed_dir)
    assert report['leakage_verified'] is True
    assert report['total_unique_covers'] == 10
    assert report['total_images'] == 50
    assert report['splits']['train']['unique_covers'] == 4
    assert report['splits']['val']['unique_covers'] == 1
    assert report['splits']['test']['unique_covers'] == 5


def test_import_existing_dataset(tmp_path):
    """Verify importing custom existing train/val/test folders into manifest CSVs."""
    from data.import_existing_dataset import parse_existing_train_val_test_folders
    
    ds_root = os.path.join(tmp_path, "my_custom_ds")
    train_clean = os.path.join(ds_root, "train", "clean")
    train_stego = os.path.join(ds_root, "train", "stego")
    os.makedirs(train_clean, exist_ok=True)
    os.makedirs(train_stego, exist_ok=True)

    img = Image.new("L", (32, 32), color=128)
    img.save(os.path.join(train_clean, "img1.png"))
    img.save(os.path.join(train_stego, "img1_stego.png"))

    out_dir = os.path.join(tmp_path, "processed")
    parse_existing_train_val_test_folders(ds_root, output_dir=out_dir)

    train_csv = os.path.join(out_dir, "manifest_train.csv")
    assert os.path.isfile(train_csv)
