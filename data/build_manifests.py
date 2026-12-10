"""
Generate manifest CSVs from the archive(1) dataset for StegoShield training/evaluation.

Dataset layout (as shipped):
    archive (1)/{split}/{split}/clean/<cover_id>.png
    archive (1)/{split}/{split}/stego/image_<cover_id>_<payload>_<n>.png
    archive (1)/test/test/stego_b64/image_<cover_id>_<payload>_<n>.png
    archive (1)/test/test/stego_zip/image_<cover_id>_<payload>_<n>.png

Emitted manifests (in data/processed/):
    manifest_train.csv      clean + stego              (matched training set)
    manifest_val.csv        clean + stego              (matched validation set)
    manifest_test.csv       clean + stego              (matched test set)
    manifest_test_b64.csv   clean + stego_b64          (mismatched: base64-encoded payloads)
    manifest_test_zip.csv   clean + stego_zip          (mismatched: zip-compressed payloads)

Paths are written *relative to the project root* so a manifest stays valid when the
project directory is moved or copied.

Cover IDs live in a single shared namespace across clean and stego rows, so the
cross-split leakage check in data/verify_dataset.py actually compares comparable keys.
"""
import os
import csv
import re
import argparse

import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_ROOT = os.path.join(PROJECT_ROOT, "archive (1)")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "processed")

IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.pgm')

# archive(1) encodes the payload family in the filename as a short token.
PAYLOAD_TYPE_MAP = {
    'js': 'js',
    'javascript': 'js',
    'html': 'html_js',
    'jsinhtml': 'html_js',
    'ps': 'powershell',
    'powershell': 'powershell',
    'eth': 'ethereum',
    'ethereum': 'ethereum',
    'url': 'url_ip',
    'ip': 'url_ip',
}

# image_00001_eth_0.png -> cover 00001, payload token 'eth', instance 0
STEGO_RE = re.compile(r'^image_(\d+)_([a-zA-Z]+)_(\d+)$')
# 00001.png -> cover 00001
CLEAN_RE = re.compile(r'^(\d+)$')

# Directory name -> embedding variant label.
VARIANT_BY_DIR = {
    'stego': 'plain',
    'stego_b64': 'b64',
    'stego_zip': 'zip',
}


def parse_stego_filename(filename):
    """
    Parse a stego filename into (cover_id, algorithm).

    Returns (None, None) when the name does not match the expected pattern, so callers
    can surface it rather than silently bucketing it as 'unknown'.
    """
    base = os.path.splitext(filename)[0]
    m = STEGO_RE.match(base)
    if not m:
        return None, None
    cover_id, token = m.group(1), m.group(2).lower()
    return cover_id, PAYLOAD_TYPE_MAP.get(token, f"unmapped_{token}")


def parse_clean_filename(filename):
    """Parse a clean cover filename into its cover_id, or None if it does not match."""
    base = os.path.splitext(filename)[0]
    m = CLEAN_RE.match(base)
    return m.group(1) if m else None


def _rel(path):
    """Project-root-relative path with forward slashes, for portable manifests."""
    return os.path.relpath(path, PROJECT_ROOT).replace(os.sep, '/')


def _list_images(directory):
    if not os.path.isdir(directory):
        return []
    return [f for f in sorted(os.listdir(directory)) if f.lower().endswith(IMAGE_EXTS)]


def measure_payload(cover_path, stego_path):
    """
    Measure the true embedding rate of a stego image against its cover.

    Counts LSBs that differ across all colour channels. Under LSB replacement each
    embedded bit flips the host LSB with probability 1/2, so the embedded payload is
    about twice the number of changed LSBs.

    Returns dict with lsb_changed, payload_bytes and payload_bpp (bits per LSB slot
    across all 3 channels), or None when the pair cannot be compared.
    """
    try:
        cover = np.array(Image.open(cover_path).convert('RGB'), dtype=np.uint8)
        stego = np.array(Image.open(stego_path).convert('RGB'), dtype=np.uint8)
    except Exception:
        return None

    if cover.shape != stego.shape:
        return None

    lsb_changed = int(np.count_nonzero((cover & 1) != (stego & 1)))
    payload_bits = 2.0 * lsb_changed
    slots = float(cover.size)  # H * W * 3 LSB slots

    return {
        'lsb_changed': lsb_changed,
        'payload_bytes': round(payload_bits / 8.0, 1),
        'payload_bpp': payload_bits / slots if slots else 0.0,
    }


def build_records(split_name, stego_dirname, compute_bpp=False):
    """
    Build manifest records for one split, pairing the split's clean covers with the
    stego images from `stego_dirname` ('stego', 'stego_b64' or 'stego_zip').

    Clean rows are always included so accuracy/FPR/AUC remain computable for every
    manifest, including the mismatched ones.
    """
    # The archive nests each split one level deep: archive (1)/train/train/...
    split_dir = os.path.join(DATASET_ROOT, split_name, split_name)
    if not os.path.isdir(split_dir):
        split_dir = os.path.join(DATASET_ROOT, split_name)

    clean_dir = os.path.join(split_dir, "clean")
    stego_dir = os.path.join(split_dir, stego_dirname)
    variant = VARIANT_BY_DIR.get(stego_dirname, stego_dirname)

    records = []
    skipped = []
    # cover_id -> absolute path, used to measure the true payload of each stego image.
    cover_paths = {}

    for f in _list_images(clean_dir):
        cover_id = parse_clean_filename(f)
        if cover_id is None:
            skipped.append(os.path.join(clean_dir, f))
            continue
        abs_path = os.path.join(clean_dir, f)
        cover_paths[cover_id] = abs_path
        records.append({
            'rel_path': _rel(abs_path),
            'label': 0,
            'algorithm': 'clean',
            'variant': 'clean',
            'payload_bpp': 0.0,
            'payload_bytes': 0.0,
            'lsb_changed': 0,
            'cover_id': cover_id,
        })

    for f in _list_images(stego_dir):
        cover_id, algorithm = parse_stego_filename(f)
        if cover_id is None:
            skipped.append(os.path.join(stego_dir, f))
            continue
        abs_path = os.path.join(stego_dir, f)
        row = {
            'rel_path': _rel(abs_path),
            'label': 1,
            'algorithm': algorithm,
            'variant': variant,
            'payload_bpp': '',
            'payload_bytes': '',
            'lsb_changed': '',
            'cover_id': cover_id,
        }

        # Measured payload, not an assumed constant: the classical benchmark's MAE is
        # only meaningful against a real embedding rate.
        if compute_bpp:
            cover_path = cover_paths.get(cover_id)
            measured = measure_payload(cover_path, abs_path) if cover_path else None
            if measured:
                row.update(measured)

        records.append(row)

    return records, skipped


def write_manifest(records, out_file):
    fieldnames = ['rel_path', 'label', 'algorithm', 'variant',
                  'payload_bpp', 'payload_bytes', 'lsb_changed', 'cover_id']
    with open(out_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def summarise(name, records, out_file):
    clean_count = sum(1 for r in records if r['label'] == 0)
    stego_count = sum(1 for r in records if r['label'] == 1)
    algos = {}
    for r in records:
        if r['label'] == 1:
            algos[r['algorithm']] = algos.get(r['algorithm'], 0) + 1
    covers = len({r['cover_id'] for r in records})

    measured = [float(r['payload_bpp']) for r in records
                if r['label'] == 1 and r['payload_bpp'] not in ('', None)]
    bpp_note = ""
    if measured:
        bpp_note = f", mean payload {np.mean(measured):.4f} bpp (3-channel)"

    print(f"{name}: {len(records)} rows ({clean_count} clean, {stego_count} stego), "
          f"{covers} unique covers{bpp_note}")
    if algos:
        print(f"    payload types: {dict(sorted(algos.items()))}")
    print(f"    -> {out_file}")


def main():
    parser = argparse.ArgumentParser(description="StegoShield manifest builder")
    parser.add_argument(
        "--compute-bpp", action="store_true",
        help="Measure each stego image's true embedding rate against its cover "
             "(reads every image pair; slow but makes payload_bpp real)."
    )
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not os.path.isdir(DATASET_ROOT):
        raise SystemExit(f"Dataset root not found: {DATASET_ROOT}")

    # (manifest name, split, stego subdirectory)
    targets = [
        ('manifest_train', 'train', 'stego'),
        ('manifest_val', 'val', 'stego'),
        ('manifest_test', 'test', 'stego'),
        ('manifest_test_b64', 'test', 'stego_b64'),
        ('manifest_test_zip', 'test', 'stego_zip'),
    ]

    all_skipped = []
    for name, split, stego_dirname in targets:
        records, skipped = build_records(split, stego_dirname, compute_bpp=args.compute_bpp)
        if not records:
            print(f"{name}: no images found for split '{split}/{stego_dirname}' — skipped")
            continue
        out_file = os.path.join(OUTPUT_DIR, f"{name}.csv")
        write_manifest(records, out_file)
        summarise(name, records, out_file)
        all_skipped.extend(skipped)

    if all_skipped:
        print(f"\nWARNING: {len(all_skipped)} file(s) did not match the expected "
              f"naming pattern and were excluded. First few:")
        for p in all_skipped[:5]:
            print(f"  {p}")

    if not args.compute_bpp:
        print("\nNote: payload_bpp left blank. Re-run with --compute-bpp to measure "
              "true embedding rates (required for the classical MAE benchmark).")

    print("\nManifest generation complete.")


if __name__ == '__main__':
    main()
