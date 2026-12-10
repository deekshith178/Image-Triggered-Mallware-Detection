"""
StegoShield Dataset Verification & Statistics Reporter

Validates manifest files for zero cross-split cover leakage, checks class balance,
and generates a verified dataset statistics summary table.

Every figure emitted here is counted from the manifests. The split percentages and the
leakage result are computed, not asserted as text, so the report cannot claim a property
the data does not have.
"""

import os
import csv
import sys
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def safe_print(text: str) -> None:
    """
    Print text that may contain non-ASCII characters on a console that cannot encode them.

    The report body uses '∩' for set intersection. On Windows the default console encoding
    is cp1252, which has no code point for it, so a plain print() raised
    UnicodeEncodeError *after* the report file had already been written — the verification
    passed but the command exited non-zero. The file is always written as UTF-8; only the
    console rendering degrades.
    """
    try:
        print(text)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or 'ascii'
        print(text.encode(enc, errors='replace').decode(enc, errors='replace'))

TRAIN_VAL_TEST = ['train', 'val', 'test']

# Mismatched-embedding evaluation manifests (same covers as test, different encoding).
MISMATCHED = [
    ('test_b64', 'Base64-encoded payloads'),
    ('test_zip', 'Zip-compressed payloads'),
]

# Payload families present in archive(1); order fixes the report column order.
PAYLOAD_TYPES = ['js', 'html_js', 'powershell', 'ethereum', 'url_ip']


def read_manifest(manifest_path):
    """Read a manifest CSV into a list of row dicts. Returns [] when absent."""
    if not os.path.isfile(manifest_path):
        return []
    with open(manifest_path, 'r', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def summarise_rows(rows):
    """Count class balance, unique covers, payload types and measured payload rate."""
    cover_ids = set()
    clean_count = 0
    stego_count = 0
    algo_counts = {}
    bpps = []

    for row in rows:
        cover_ids.add(row['cover_id'])
        if int(row['label']) == 0:
            clean_count += 1
        else:
            stego_count += 1
            algo = row.get('algorithm', 'unknown')
            algo_counts[algo] = algo_counts.get(algo, 0) + 1
            bpp = row.get('payload_bpp', '')
            if bpp not in ('', None):
                try:
                    bpps.append(float(bpp))
                except ValueError:
                    pass

    total = clean_count + stego_count
    return {
        'total_images': total,
        'clean_count': clean_count,
        'stego_count': stego_count,
        'unique_covers': len(cover_ids),
        'algo_counts': algo_counts,
        'cover_ids': cover_ids,
        'mean_payload_bpp': (sum(bpps) / len(bpps)) if bpps else None,
        'payload_measured': len(bpps),
        # A model that always predicts the majority class scores this. Val accuracy has
        # to beat it before it means anything.
        'majority_baseline_pct': (max(clean_count, stego_count) / total * 100.0) if total else 0.0,
    }


def verify_and_report(manifest_dir: str = "data/processed") -> dict:
    """
    Reads manifest CSV files, measures cross-split cover ID leakage, and returns
    exact measured dataset statistics.
    """
    if not os.path.isabs(manifest_dir):
        manifest_dir = os.path.join(PROJECT_ROOT, manifest_dir)

    stats = {}
    for split in TRAIN_VAL_TEST:
        manifest_path = os.path.join(manifest_dir, f"manifest_{split}.csv")
        rows = read_manifest(manifest_path)
        if not rows:
            print(f"Error: Missing or empty manifest file '{manifest_path}'")
            return {}
        stats[split] = summarise_rows(rows)

    mismatched_stats = {}
    for key, _desc in MISMATCHED:
        rows = read_manifest(os.path.join(manifest_dir, f"manifest_{key}.csv"))
        if rows:
            mismatched_stats[key] = summarise_rows(rows)

    # --- Measured cross-split leakage ---------------------------------------------
    train_ids = stats['train']['cover_ids']
    val_ids = stats['val']['cover_ids']
    test_ids = stats['test']['cover_ids']

    overlaps = {
        'train_val': train_ids & val_ids,
        'train_test': train_ids & test_ids,
        'val_test': val_ids & test_ids,
    }
    total_overlap = sum(len(v) for v in overlaps.values())

    total_unique_covers = len(train_ids | val_ids | test_ids)
    total_images_all = sum(stats[s]['total_images'] for s in TRAIN_VAL_TEST)
    leakage_pct = (total_overlap / total_unique_covers * 100.0) if total_unique_covers else 0.0

    for name, ids in overlaps.items():
        a, b = name.split('_')
        assert not ids, (
            f"DATA LEAKAGE DETECTED between {a} and {b}: {len(ids)} shared cover IDs "
            f"(e.g. {sorted(ids)[:5]})"
        )

    # --- Markdown summary ---------------------------------------------------------
    def pct(split):
        return (stats[split]['total_images'] / total_images_all * 100.0) if total_images_all else 0.0

    md_lines = [
        "# StegoShield — Verified Dataset Statistics",
        "",
        "All figures below are counted directly from the manifest CSVs.",
        "",
        "| Split | Share | Unique Covers | Clean (Cover) | Stego | Total Images | Majority Baseline |",
        "|---|---|---|---|---|---|---|",
    ]
    for split in TRAIN_VAL_TEST:
        s = stats[split]
        md_lines.append(
            f"| **{split.capitalize()}** | {pct(split):.0f}% | {s['unique_covers']} | "
            f"{s['clean_count']} | {s['stego_count']} | {s['total_images']} | "
            f"{s['majority_baseline_pct']:.2f}% |"
        )
    md_lines.append(
        f"| **Total** | **100%** | **{total_unique_covers}** | "
        f"**{sum(stats[s]['clean_count'] for s in TRAIN_VAL_TEST)}** | "
        f"**{sum(stats[s]['stego_count'] for s in TRAIN_VAL_TEST)}** | "
        f"**{total_images_all}** | — |"
    )
    md_lines += [
        "",
        "> **Majority Baseline** is the accuracy obtained by always predicting the larger "
        "class. Because the splits are class-imbalanced, a detector must beat this number "
        "before its accuracy carries any information.",
        "",
        "### Cross-Split Cover Leakage (Measured)",
        "",
        "| Split Pair | Shared Cover IDs |",
        "|---|---|",
        f"| Train ∩ Val | {len(overlaps['train_val'])} |",
        f"| Train ∩ Test | {len(overlaps['train_test'])} |",
        f"| Val ∩ Test | {len(overlaps['val_test'])} |",
        f"| **Total leakage** | **{total_overlap} of {total_unique_covers} covers "
        f"({leakage_pct:.2f}%)** |",
        "",
        "### Payload Type Distribution (Stego Images)",
        "",
        "| Split | " + " | ".join(t.replace('_', ' ') for t in PAYLOAD_TYPES) + " | Other |",
        "|---" * (len(PAYLOAD_TYPES) + 2) + "|",
    ]
    for split in TRAIN_VAL_TEST:
        ac = stats[split]['algo_counts']
        known = " | ".join(str(ac.get(t, 0)) for t in PAYLOAD_TYPES)
        other = sum(v for k, v in ac.items() if k not in PAYLOAD_TYPES)
        md_lines.append(f"| **{split.capitalize()}** | {known} | {other} |")

    # Measured embedding rate, when build_manifests.py was run with --compute-bpp.
    measured_splits = [s for s in TRAIN_VAL_TEST if stats[s]['mean_payload_bpp'] is not None]
    if measured_splits:
        md_lines += [
            "",
            "### Measured Embedding Rate",
            "",
            "| Split | Stego Images Measured | Mean Payload (bpp, 3-channel) |",
            "|---|---|---|",
        ]
        for split in measured_splits:
            s = stats[split]
            md_lines.append(
                f"| **{split.capitalize()}** | {s['payload_measured']} | "
                f"{s['mean_payload_bpp']:.4f} |"
            )
        md_lines.append("")
        md_lines.append(
            "> Measured by counting LSBs that differ between each stego image and its own "
            "cover, across all three colour channels."
        )
    else:
        md_lines += [
            "",
            "> Embedding rate not measured. Re-run "
            "`python data/build_manifests.py --compute-bpp` to populate `payload_bpp`.",
        ]

    if mismatched_stats:
        md_lines += [
            "",
            "### Mismatched-Embedding Evaluation Sets",
            "",
            "Held-out test covers re-embedded with a different payload encoding. Used to "
            "measure generalisation to embedding variants never seen in training.",
            "",
            "| Manifest | Description | Clean | Stego | Total Images |",
            "|---|---|---|---|---|",
        ]
        for key, desc in MISMATCHED:
            if key in mismatched_stats:
                s = mismatched_stats[key]
                md_lines.append(
                    f"| `manifest_{key}.csv` | {desc} | {s['clean_count']} | "
                    f"{s['stego_count']} | {s['total_images']} |"
                )

    report_text = "\n".join(md_lines)

    report_file = os.path.join(manifest_dir, "dataset_statistics.md")
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report_text)

    safe_print("\n" + report_text + "\n")
    safe_print(f"Verified dataset statistics report saved to: {report_file}")

    # cover_ids are large sets; drop them from the returned payload.
    clean_stats = {
        s: {k: v for k, v in stats[s].items() if k != 'cover_ids'}
        for s in TRAIN_VAL_TEST
    }
    clean_mismatched = {
        k: {kk: vv for kk, vv in v.items() if kk != 'cover_ids'}
        for k, v in mismatched_stats.items()
    }

    return {
        'total_unique_covers': total_unique_covers,
        'total_images': total_images_all,
        'splits': clean_stats,
        'mismatched': clean_mismatched,
        'split_share_pct': {s: pct(s) for s in TRAIN_VAL_TEST},
        'leakage_cover_count': total_overlap,
        'leakage_pct': leakage_pct,
        'leakage_verified': total_overlap == 0,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="StegoShield Dataset Verification Script")
    parser.add_argument("--manifest_dir", type=str, default="data/processed",
                        help="Path to directory containing CSV manifests")
    args = parser.parse_args()
    verify_and_report(args.manifest_dir)
