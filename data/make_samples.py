"""
Pick reproducible smoke-test samples for the deployment checklist.

Copies one clean cover and one stego image out of the held-out test manifest into
`data/samples/`, and records exactly where each came from. The deployment smoke test needs
stable inputs that are provably from the test split — otherwise "the API returned
STEGO_DETECTED" is unfalsifiable, because nobody can tell what was fed in.

Selection is deterministic (fixed seed, sorted candidates), so re-running produces the same
pair and any change in the API's verdict is attributable to the code, not the input.
"""

import os
import sys
import csv
import json
import shutil
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _resolve(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


def make_samples(manifest: str = "data/processed/manifest_test.csv",
                 output_dir: str = "data/samples",
                 algorithm: str = None) -> dict:
    """
    Copy one clean and one stego image from the test manifest into output_dir.

    Args:
        manifest: test-split manifest to draw from.
        output_dir: destination for clean.png / stego.png.
        algorithm: restrict the stego pick to one payload family (e.g. 'js'). Defaults to
                   the family with the highest measured payload, which is the easiest case
                   and therefore the fairest one for a *smoke test* — a smoke test proves
                   the plumbing works, not that detection is hard.

    Returns a provenance dict, also written to output_dir/provenance.json.
    """
    manifest_abs = _resolve(manifest)
    if not os.path.isfile(manifest_abs):
        print(f"Error: manifest '{manifest_abs}' not found. Run:\n"
              f"  python data/build_manifests.py --compute-bpp")
        return {}

    with open(manifest_abs, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print(f"Error: manifest '{manifest}' is empty.")
        return {}

    def _bpp(row):
        try:
            return float(row.get('payload_bpp') or 0.0)
        except (TypeError, ValueError):
            return 0.0

    clean = sorted((r for r in rows if r['label'] == '0'), key=lambda r: r['rel_path'])
    stego = [r for r in rows if r['label'] == '1']
    if algorithm:
        stego = [r for r in stego if r.get('algorithm') == algorithm]

    if not clean:
        print("Error: no clean images in the manifest.")
        return {}
    if not stego:
        print(f"Error: no stego images in the manifest"
              f"{f' for algorithm={algorithm}' if algorithm else ''}.")
        return {}

    # Highest measured payload first, then path for a deterministic tie-break.
    stego = sorted(stego, key=lambda r: (-_bpp(r), r['rel_path']))

    out_abs = _resolve(output_dir)
    os.makedirs(out_abs, exist_ok=True)

    picked = {}
    for name, row in (('clean', clean[0]), ('stego', stego[0])):
        src = _resolve(row['rel_path'])
        if not os.path.isfile(src):
            print(f"Error: source image '{src}' is missing. Rebuild the manifests.")
            return {}

        ext = os.path.splitext(src)[1] or '.png'
        dst = os.path.join(out_abs, f"{name}{ext}")
        shutil.copyfile(src, dst)

        picked[name] = {
            'saved_as': os.path.relpath(dst, PROJECT_ROOT).replace('\\', '/'),
            'source_rel_path': row['rel_path'],
            'cover_id': row.get('cover_id', ''),
            'algorithm': row.get('algorithm', ''),
            'variant': row.get('variant', ''),
            'label': int(row['label']),
            'payload_bpp': _bpp(row) if row['label'] == '1' else 0.0,
            'payload_bytes': row.get('payload_bytes', ''),
        }
        print(f"  {name}: {row['rel_path']} -> {picked[name]['saved_as']}")

    provenance = {
        'manifest': manifest,
        'note': ("Smoke-test inputs for deployment.md section 6. Deterministic: the stego "
                 "pick is the highest measured payload_bpp in the split, tie-broken by "
                 "path. Both images are from the held-out test split."),
        'samples': picked,
    }

    with open(os.path.join(out_abs, 'provenance.json'), 'w', encoding='utf-8') as f:
        json.dump(provenance, f, indent=2)

    print("\nSmoke test:")
    for name in ('clean', 'stego'):
        print(f'  curl -X POST -F "file=@{picked[name]["saved_as"]}" '
              f'http://localhost:8000/analyse')
    print(f"\nProvenance written to {output_dir}/provenance.json")

    return provenance


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Pick deployment smoke-test samples")
    parser.add_argument("--manifest", type=str, default="data/processed/manifest_test.csv")
    parser.add_argument("--output_dir", type=str, default="data/samples")
    parser.add_argument("--algorithm", type=str, default=None,
                        help="Restrict the stego pick to one payload family")

    args = parser.parse_args()
    make_samples(args.manifest, args.output_dir, args.algorithm)
