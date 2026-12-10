"""
Import Pre-Existing Custom Steganographic Dataset

Parses pre-existing cover and stego image folders (or pre-divided train/val/test directories)
and builds data/processed/manifest_*.csv files for training SRNet and JPEGNet models.
Includes dataset size sanity checks.
"""

import sys
import os
import csv
import argparse
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.split_dataset import extract_cover_id, check_dataset_size_sanity


def create_manifest_from_directory(
    image_dir: str,
    output_csv_path: str,
    default_label: int = None,
    default_algo: str = "stego_custom"
) -> dict:
    """
    Build a CSV manifest file directly from an existing directory of images.
    """
    os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
    records = []
    unique_covers = set()

    for root, dirs, files in os.walk(image_dir):
        for f in files:
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.pgm')):
                abs_path = os.path.abspath(os.path.join(root, f))
                try:
                    rel_path = os.path.relpath(abs_path, start=os.getcwd())
                except ValueError:
                    rel_path = abs_path

                # Determine label (0 = clean cover, 1 = stego) from folder name or filename
                lower_root = root.lower()
                if default_label is not None:
                    label = default_label
                elif 'clean' in lower_root or 'cover' in lower_root:
                    label = 0
                elif 'stego' in lower_root or 'wow' in lower_root or 'lsb' in lower_root or 'uniward' in lower_root or 'hill' in lower_root:
                    label = 1
                else:
                    label = 1 if 'stego' in f.lower() else 0

                # Determine algorithm
                if label == 0:
                    algo = 'clean'
                    payload = 0.0
                else:
                    if 'wow' in lower_root or 'wow' in f.lower():
                        algo = 'wow'
                    elif 'lsb' in lower_root or 'lsb' in f.lower():
                        algo = 'lsb'
                    elif 'uniward' in lower_root or 'uniward' in f.lower():
                        algo = 's_uniward'
                    elif 'hill' in lower_root or 'hill' in f.lower():
                        algo = 'hill'
                    else:
                        algo = default_algo
                    payload = 0.4

                cover_id = extract_cover_id(f)
                unique_covers.add(cover_id)

                records.append({
                    'abs_path': abs_path,
                    'rel_path': rel_path,
                    'label': label,
                    'algorithm': algo,
                    'payload_bpp': payload,
                    'cover_id': cover_id
                })

    with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['abs_path', 'rel_path', 'label', 'algorithm', 'payload_bpp', 'cover_id']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Created manifest '{output_csv_path}': {len(records)} images ({len(unique_covers)} unique covers).")
    return {'num_images': len(records), 'num_unique_covers': len(unique_covers)}


def parse_existing_train_val_test_folders(dataset_root: str, output_dir: str = "data/processed") -> dict:
    """
    Parses a dataset directory containing train/, val/, and test/ subdirectories.
    Checks dataset size sanity against academic standards.
    """
    train_dir = os.path.join(dataset_root, "train")
    val_dir = os.path.join(dataset_root, "val")
    test_dir = os.path.join(dataset_root, "test")

    stats_train = create_manifest_from_directory(train_dir, os.path.join(output_dir, "manifest_train.csv")) if os.path.exists(train_dir) else {'num_images': 0, 'num_unique_covers': 0}
    stats_val = create_manifest_from_directory(val_dir, os.path.join(output_dir, "manifest_val.csv")) if os.path.exists(val_dir) else {'num_images': 0, 'num_unique_covers': 0}
    stats_test = create_manifest_from_directory(test_dir, os.path.join(output_dir, "manifest_test.csv")) if os.path.exists(test_dir) else {'num_images': 0, 'num_unique_covers': 0}

    total_covers = stats_train['num_unique_covers'] + stats_val['num_unique_covers'] + stats_test['num_unique_covers']
    
    print(f"\nImport Summary: Train={stats_train['num_images']} ({stats_train['num_unique_covers']} covers), Val={stats_val['num_images']} ({stats_val['num_unique_covers']} covers), Test={stats_test['num_images']} ({stats_test['num_unique_covers']} covers).")
    
    # Dataset size sanity check
    check_dataset_size_sanity(stats_train['num_unique_covers'], split_name="Train")

    return {
        'train': stats_train,
        'val': stats_val,
        'test': stats_test,
        'total_covers': total_covers
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Import Pre-Existing Custom Steganography Dataset")
    parser.add_argument("--dataset_root", type=str, required=True, help="Path to your dataset directory containing train/val/test folders")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Output directory for CSV manifests")

    args = parser.parse_args()
    parse_existing_train_val_test_folders(args.dataset_root, args.output_dir)
