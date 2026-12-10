"""
StegoShield Non-Leaking Dataset Splitter

Groups all cover and derived stego images by root Cover ID to ensure zero pair leakage
across Train, Validation, and Test splits.
"""

import os
import re
import csv
import argparse
import numpy as np


def extract_cover_id(filename: str) -> str:
    """Extract root cover identifier from filename (e.g., '1.png' -> '1', 'cover_0001_stego_lsb_0.4.png' -> 'cover_0001')."""
    base = os.path.splitext(filename)[0]
    # Remove payload rate suffix if present at end (e.g. _0.4, _0.2, _0.1)
    base = re.sub(r'_\d+\.\d+$', '', base)
    # Remove known stego algorithm tag suffixes iteratively
    stego_tags = r'_(stego|lsb_matching|lsb|wow|s_uniward|hill|jsteg)'
    while re.search(stego_tags + r'$', base, flags=re.IGNORECASE):
        base = re.sub(stego_tags + r'$', '', base, flags=re.IGNORECASE)
    return base


def check_dataset_size_sanity(num_unique_covers: int, split_name: str = "Train") -> bool:
    """
    Checks dataset size against standard academic steganalysis thresholds (e.g., BOSSbase 1,000 - 10,000 covers).
    Reports explicit warnings if cover count is too small to yield valid, representative results.
    """
    recommended_min = 1000
    absolute_min = 100

    if num_unique_covers < absolute_min:
        print("\n" + "=" * 80)
        print(f"[CRITICAL WARNING] TINY {split_name.upper()} DATASET DETECTED: {num_unique_covers} UNIQUE COVERS")
        print("Academic steganalysis standards (e.g., BOSSbase v1.01) require at least 1,000 to 10,000 unique covers.")
        print(f"Training on {num_unique_covers} covers will result in SEVERE OVERFITTING/MEMORIZATION.")
        print("Results from this dataset MUST be labeled as 'Pipeline Smoke Test Only' and are INVALID for technical reporting!")
        print("=" * 80 + "\n")
        return False
    elif num_unique_covers < recommended_min:
        print("\n" + "=" * 80)
        print(f"[WARNING] SUB-OPTIMAL {split_name.upper()} DATASET SIZE: {num_unique_covers} UNIQUE COVERS")
        print("Academic literature recommends >= 1,000 unique cover images for statistical convergence.")
        print("Consider adding more cover images before publishing final benchmark tables.")
        print("=" * 80 + "\n")
        return True
    else:
        print(f"[SANITY CHECK PASSED] {split_name} dataset contains {num_unique_covers} unique covers (>= {recommended_min}).")
        return True


def perform_dataset_split(
    raw_dir: str,
    output_dir: str,
    train_ratio: float = 0.40,
    val_ratio: float = 0.10,
    test_ratio: float = 0.50,
    seed: int = 42
):
    """
    Scans raw_dir for cover and stego images, groups by root cover ID, and writes CSV manifests.
    """
    os.makedirs(output_dir, exist_ok=True)
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Split ratios must sum to 1.0"

    # Collect all image files recursively under raw_dir
    valid_exts = ('.png', '.pgm', '.jpg', '.jpeg', '.bmp')
    records_by_cover_id = {}

    for root, _, files in os.walk(raw_dir):
        for f in files:
            if not f.lower().endswith(valid_exts):
                continue
            full_path = os.path.relpath(os.path.join(root, f), start=raw_dir)
            cover_id = extract_cover_id(f)

            # Determine label and algorithm metadata from directory path or filename
            path_lower = full_path.lower()
            if 'stego' in path_lower:
                label = 1
                # Infer algorithm name from folder structure if available
                parts = path_lower.split(os.sep)
                algo = 'stego_unknown'
                payload = 0.4
                for part in parts:
                    if part in ('lsb', 'lsb_matching', 'wow', 's_uniward', 'hill', 'jsteg'):
                        algo = part
                    elif '_' in part:
                        subparts = part.split('_')
                        if subparts[0] in ('lsb', 'wow', 's_uniward', 'hill', 'jsteg'):
                            algo = subparts[0]
                            try:
                                payload = float(subparts[1])
                            except (ValueError, IndexError):
                                pass
            else:
                label = 0
                algo = 'clean'
                payload = 0.0

            record = {
                'rel_path': full_path,
                'abs_path': os.path.abspath(os.path.join(raw_dir, full_path)),
                'cover_id': cover_id,
                'label': label,
                'algorithm': algo,
                'payload_bpp': payload
            }

            if cover_id not in records_by_cover_id:
                records_by_cover_id[cover_id] = []
            records_by_cover_id[cover_id].append(record)

    all_cover_ids = sorted(list(records_by_cover_id.keys()))
    if not all_cover_ids:
        print(f"Warning: No images found under raw directory '{raw_dir}'")
        return {}

    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(all_cover_ids)

    n_total = len(shuffled_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_ids = set(shuffled_ids[:n_train])
    val_ids = set(shuffled_ids[n_train:n_train + n_val])
    test_ids = set(shuffled_ids[n_train + n_val:])

    split_map = {'train': train_ids, 'val': val_ids, 'test': test_ids}
    manifest_counts = {'train': 0, 'val': 0, 'test': 0}

    fieldnames = ['rel_path', 'abs_path', 'cover_id', 'label', 'algorithm', 'payload_bpp', 'split']

    for split_name, id_set in split_map.items():
        manifest_path = os.path.join(output_dir, f"manifest_{split_name}.csv")
        with open(manifest_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()

            for cover_id in sorted(list(id_set)):
                for rec in records_by_cover_id[cover_id]:
                    rec_copy = rec.copy()
                    rec_copy['split'] = split_name
                    writer.writerow(rec_copy)
                    manifest_counts[split_name] += 1

    print(f"Dataset split complete across {n_total} unique cover IDs:")
    print(f"  Train: {len(train_ids)} cover IDs ({manifest_counts['train']} total images) -> {os.path.join(output_dir, 'manifest_train.csv')}")
    print(f"  Val:   {len(val_ids)} cover IDs ({manifest_counts['val']} total images) -> {os.path.join(output_dir, 'manifest_val.csv')}")
    print(f"  Test:  {len(test_ids)} cover IDs ({manifest_counts['test']} total images) -> {os.path.join(output_dir, 'manifest_test.csv')}")

    # Dataset size sanity check
    check_dataset_size_sanity(len(train_ids), split_name="Train")

    return manifest_counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="StegoShield Non-Leaking Dataset Splitter")
    parser.add_argument("--raw_dir", type=str, default="data/raw", help="Path to raw dataset directory")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Path to write split CSV manifests")
    parser.add_argument("--train_ratio", type=float, default=0.40)
    parser.add_argument("--val_ratio", type=float, default=0.10)
    parser.add_argument("--test_ratio", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    perform_dataset_split(args.raw_dir, args.output_dir, args.train_ratio, args.val_ratio, args.test_ratio, args.seed)
