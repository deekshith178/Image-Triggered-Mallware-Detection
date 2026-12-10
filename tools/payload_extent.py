"""
Where in the image does this dataset's payload actually live, and how big is it?

Motivation: the spatial branch centre-crops 512x512 covers to 256x256, i.e. rows 128-383.
If the embedder writes sequentially from the top-left, a small payload occupies only the
first few rows -- and the crop the detector sees is then *bit-identical to the cover*. The
model would be trained on pairs that carry no evidence, and no amount of training would
fix it. That is a property of the dataset, not of the detector, so it has to be measured
before any training claim is made.

For a sample of stego images per payload family this records:
  * changed LSBs (all 3 channels) and the implied payload bytes
  * the last image row containing any changed LSB (the payload's vertical extent)
  * how many changed LSBs survive a centre crop to 256x256
  * how many survive a top-left crop to 256x256

Run:  python tools/payload_extent.py [--per-family 60]
Writes: reports/payload_extent.md  (+ prints the same table)
"""

import os
import sys
import csv
import argparse
from collections import defaultdict

import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

MANIFESTS = {
    'train': 'data/processed/manifest_train.csv',
    'val': 'data/processed/manifest_val.csv',
    'test': 'data/processed/manifest_test.csv',
    'test_b64': 'data/processed/manifest_test_b64.csv',
    'test_zip': 'data/processed/manifest_test_zip.csv',
}


def _abs(rel):
    return os.path.join(PROJECT_ROOT, rel.replace('/', os.sep))


def load_rows(manifest):
    path = _abs(manifest)
    if not os.path.isfile(path):
        return [], {}
    stego, covers = [], {}
    with open(path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if int(r['label']) == 0:
                covers[r['cover_id']] = r['rel_path']
            else:
                stego.append(r)
    return stego, covers


def measure(cover_path, stego_path, crop=256):
    cover = np.array(Image.open(_abs(cover_path)).convert('RGB'), dtype=np.uint8)
    stego = np.array(Image.open(_abs(stego_path)).convert('RGB'), dtype=np.uint8)
    if cover.shape != stego.shape:
        return None

    diff = (cover & 1) != (stego & 1)
    total = int(diff.sum())
    h, w = diff.shape[:2]

    rows = np.flatnonzero(diff.any(axis=(1, 2)))
    last_row = int(rows[-1]) if rows.size else -1

    top = (h - crop) // 2
    left = (w - crop) // 2
    centre = int(diff[top:top + crop, left:left + crop].sum())
    topleft = int(diff[0:crop, 0:crop].sum())

    return {
        'changed': total,
        'payload_bytes': 2.0 * total / 8.0,
        'last_row': last_row,
        'centre_crop_changed': centre,
        'topleft_crop_changed': topleft,
        'slots': int(cover.size),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-family', type=int, default=60,
                    help='stego images sampled per (split, family)')
    ap.add_argument('--crop', type=int, default=256)
    args = ap.parse_args()

    out_lines = [
        '# Payload extent measurement',
        '',
        'Produced by `python tools/payload_extent.py` — measures each sampled stego image',
        "against its own cover. `centre 256` is the changed-LSB count surviving the",
        'evaluation crop the spatial branch actually uses; `top-left 256` is the same count',
        'for a top-left crop. A **centre-crop count of 0 means the detector is shown a crop',
        'that is bit-identical to the cover** — an unlearnable pair.',
        '',
    ]

    for split, manifest in MANIFESTS.items():
        stego, covers = load_rows(manifest)
        if not stego:
            out_lines += [f'## {split}', '', f'_manifest missing or empty: {manifest}_', '']
            print(f'{split}: manifest missing or empty ({manifest})')
            continue

        by_family = defaultdict(list)
        for r in stego:
            by_family[r['algorithm']].append(r)

        print(f'\n=== {split} ===')
        header = (f"{'family':<12} {'n':>4} {'mean bytes':>11} {'median bytes':>13} "
                  f"{'mean last row':>14} {'centre>0':>9} {'mean centre':>12} "
                  f"{'mean top-left':>14}")
        print(header)
        print('-' * len(header))

        out_lines += [
            f'## {split}', '',
            '| family | n | mean payload bytes | median bytes | mean last row | '
            f'% with centre-crop evidence | mean changed in centre {args.crop} | '
            f'mean changed in top-left {args.crop} |',
            '|---|---|---|---|---|---|---|---|',
        ]

        for family in sorted(by_family):
            rows = by_family[family][:args.per_family]
            stats = []
            for r in rows:
                cov = covers.get(r['cover_id'])
                if not cov:
                    continue
                m = measure(cov, r['rel_path'], crop=args.crop)
                if m:
                    stats.append(m)
            if not stats:
                continue

            n = len(stats)
            mean_bytes = float(np.mean([s['payload_bytes'] for s in stats]))
            med_bytes = float(np.median([s['payload_bytes'] for s in stats]))
            mean_last = float(np.mean([s['last_row'] for s in stats]))
            centre_nonzero = 100.0 * sum(1 for s in stats if s['centre_crop_changed'] > 0) / n
            mean_centre = float(np.mean([s['centre_crop_changed'] for s in stats]))
            mean_tl = float(np.mean([s['topleft_crop_changed'] for s in stats]))

            print(f'{family:<12} {n:>4} {mean_bytes:>11.1f} {med_bytes:>13.1f} '
                  f'{mean_last:>14.1f} {centre_nonzero:>8.1f}% {mean_centre:>12.1f} '
                  f'{mean_tl:>14.1f}')
            out_lines.append(
                f'| {family} | {n} | {mean_bytes:.1f} | {med_bytes:.1f} | {mean_last:.1f} | '
                f'{centre_nonzero:.1f}% | {mean_centre:.1f} | {mean_tl:.1f} |')

        out_lines.append('')

    out_path = os.path.join(PROJECT_ROOT, 'reports', 'payload_extent.md')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(out_lines) + '\n')
    print(f'\nWritten: {out_path}')


if __name__ == '__main__':
    main()
