"""
StegoShield Classical Detector Benchmark Runner

Evaluates Chi-square, RS Analysis and Sample Pair Analysis (SPA) on whatever the manifest
actually contains, grouped by the `algorithm` column. For this dataset that means clean
covers plus the five real payload families (js / html_js / powershell / ethereum / url_ip),
all LSB-replacement in the spatial domain.

It does *not* benchmark WOW or S-UNIWARD: the adaptive-embedding simulators in
`data/embed_stego.py` exist for the synthetic fixtures in `tests/`, and no adaptive stego
appears in `data/processed/manifest_test.csv`. An earlier version of this docstring claimed
otherwise, and that claim propagated into the report as though it had been measured.
"""

import os
import sys
import csv
import argparse
import numpy as np
import pandas as pd
from PIL import Image

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.classical.chi_square import analyze_chi_square
from app.classical.rs_analysis import analyze_rs
from app.classical.sample_pair import analyze_spa


def _resolve(path: str) -> str:
    """Manifests store project-root-relative paths; abs_path is honoured for old files."""
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(project_root, path))


def evaluate_classical_detectors(manifest_path: str = "data/processed/manifest_test.csv",
                                 output_dir: str = "app/classical",
                                 max_per_class: int = None,
                                 seed: int = 0):
    """
    Run empirical benchmarking of classical detectors on manifest images.

    `max_per_class` subsamples each (label, algorithm) group to keep the run tractable —
    three estimators over 8,000 512x512 images is hours of CPU. Any subsampling is printed
    and recorded in the returned rows so the report can state it.
    """
    os.makedirs(output_dir, exist_ok=True)

    manifest_abs = _resolve(manifest_path)
    if not os.path.isfile(manifest_abs):
        print(f"Error: Manifest file '{manifest_abs}' not found. Run dataset prep first.")
        return {}

    df = pd.read_csv(manifest_abs)
    path_col = 'rel_path' if 'rel_path' in df.columns else 'abs_path'
    df['_abs'] = df[path_col].apply(_resolve)
    df = df[df['_abs'].apply(os.path.isfile)]

    total_available = len(df)
    if max_per_class:
        df = (df.groupby(['label', 'algorithm'], group_keys=False)
                .apply(lambda g: g.sample(min(len(g), max_per_class), random_state=seed)))
        print(f"Subsampled {len(df)}/{total_available} images "
              f"(max {max_per_class} per label/algorithm group).")

    records = df.to_dict('records')

    print(f"Loaded {len(records)} test image records from '{manifest_path}'. "
          f"Running classical detectors benchmark...")

    results = []

    # Evaluation counters per algorithm per detector
    # structure: stats[algo][detector] = {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0, 'payload_errors': []}
    detectors = ['chi_square', 'rs_analysis', 'sample_pair']
    algos = sorted(list(set(r['algorithm'] for r in records)))

    metrics = {algo: {d: {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0, 'errs': []} for d in detectors} for algo in algos}

    for idx, rec in enumerate(records, 1):
        img_path = rec['_abs']
        label = int(rec['label'])
        algo = rec['algorithm']
        true_payload = float(rec['payload_bpp'])

        if idx % 200 == 0 or idx == len(records):
            print(f"  {idx}/{len(records)} images analysed", flush=True)

        # Classical estimators are defined over a single 1-D sample sequence, so the luma
        # plane is the correct input here — unlike the deep branch, which needs RGB.
        img = Image.open(img_path).convert('L')
        img_np = np.array(img, dtype=np.uint8)

        # Run 3 detectors
        chi_res = analyze_chi_square(img_np)
        rs_res = analyze_rs(img_np)
        spa_res = analyze_spa(img_np)

        det_results = {
            'chi_square': chi_res,
            'rs_analysis': rs_res,
            'sample_pair': spa_res
        }

        row_res = {
            'rel_path': rec.get('rel_path', rec.get('abs_path', '')),
            'label': label,
            'algorithm': algo,
            'variant': rec.get('variant', ''),
            'payload_bpp': true_payload,
            'chi_flagged': chi_res['flagged'],
            'chi_pvalue': chi_res['p_value'],
            'rs_flagged': rs_res['flagged'],
            'rs_est_payload': rs_res['estimated_payload'],
            'spa_flagged': spa_res['flagged'],
            'spa_est_payload': spa_res['estimated_payload']
        }
        results.append(row_res)

        for d in detectors:
            flagged = det_results[d]['flagged']
            est_p = det_results[d]['estimated_payload']
            err = abs(est_p - true_payload)
            metrics[algo][d]['errs'].append(err)

            if label == 1:
                if flagged:
                    metrics[algo][d]['tp'] += 1
                else:
                    metrics[algo][d]['fn'] += 1
            else:
                if flagged:
                    metrics[algo][d]['fp'] += 1
                else:
                    metrics[algo][d]['tn'] += 1

    # Save raw detailed per-image benchmark results CSV
    results_csv = os.path.join(output_dir, "benchmark_results.csv")
    if results:
        with open(results_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    # Format Markdown Summary Report Table
    md_lines = [
        "# StegoShield — Classical Detectors Benchmark Summary",
        "",
        "Empirical evaluation of Chi-Square, RS Analysis, and Sample Pair Analysis (SPA) "
        "across test split images.",
        "",
        f"**Manifest**: `{manifest_path}` — {len(records)} images analysed"
        + (f" (subsampled from {total_available}; max {max_per_class} per group)"
           if max_per_class else "")
        + "  ",
        "",
        "Each group below contains one class only, so by construction the clean group has "
        "no TPR and the stego groups have no FPR. The **Combined vs clean baseline** table "
        "underneath is the figure to quote.",
        "",
        "| Algorithm Category | Detector | Images | Accuracy (%) | TPR (Detection Rate %) | FPR (%) | F1 Score | MAE Payload Error |",
        "|---|---|---|---|---|---|---|---|",
    ]

    summary_rows = []

    for algo in algos:
        for d in detectors:
            m = metrics[algo][d]
            tp, fp, tn, fn = m['tp'], m['fp'], m['tn'], m['fn']
            total = tp + fp + tn + fn
            if total == 0:
                continue

            acc = (tp + tn) / total * 100.0
            tpr = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
            fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
            precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            mae = np.mean(m['errs']) if m['errs'] else 0.0

            summary_rows.append({
                'algorithm': algo,
                'detector': d,
                'n': total,
                'is_clean': algo == 'clean',
                'accuracy': acc,
                'tpr': tpr,
                'fpr': fpr,
                'f1': f1,
                'mae': mae,
                'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
            })

            md_lines.append(
                f"| **{algo}** | `{d}` | {total} | {acc:.2f}% | {tpr:.2f}% | {fpr:.2f}% | "
                f"{f1:.4f} | {mae:.4f} |"
            )

    # Combined: every stego payload family measured against the shared clean baseline, so
    # accuracy, F1 and FPR are all defined on the same rows.
    combined_rows = []
    md_lines += [
        "",
        "## Combined vs clean baseline",
        "",
        "| Detector | Images | Accuracy (%) | TPR (%) | FPR (%) | F1 Score | P_E | MAE Payload Error |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for d in detectors:
        tp = sum(metrics[a][d]['tp'] for a in algos)
        fn = sum(metrics[a][d]['fn'] for a in algos)
        fp = sum(metrics[a][d]['fp'] for a in algos)
        tn = sum(metrics[a][d]['tn'] for a in algos)
        total = tp + fp + tn + fn
        if total == 0:
            continue

        acc = (tp + tn) / total * 100.0
        tpr = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = tpr / 100.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        p_e = 0.5 * (fpr / 100.0) + 0.5 * (1.0 - recall)
        all_errs = [e for a in algos for e in metrics[a][d]['errs']]
        mae = float(np.mean(all_errs)) if all_errs else 0.0

        combined_rows.append({
            'detector': d, 'n': total, 'accuracy': acc, 'tpr': tpr, 'fpr': fpr,
            'f1': f1, 'p_e': p_e, 'mae': mae,
            'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        })
        md_lines.append(
            f"| `{d}` | {total} | {acc:.2f}% | {tpr:.2f}% | {fpr:.2f}% | {f1:.4f} | "
            f"{p_e:.4f} | {mae:.4f} |"
        )

    n_clean = sum(metrics[a]['rs_analysis']['tn'] + metrics[a]['rs_analysis']['fp'] for a in algos)
    n_stego = sum(metrics[a]['rs_analysis']['tp'] + metrics[a]['rs_analysis']['fn'] for a in algos)
    if n_clean + n_stego:
        baseline = max(n_clean, n_stego) / (n_clean + n_stego) * 100.0
        md_lines += [
            "",
            f"> **Majority-class baseline: {baseline:.2f}%** ({n_clean} clean / {n_stego} "
            f"stego). A detector scoring below this is worse than always guessing the "
            f"larger class.",
        ]

    report_md = "\n".join(md_lines)
    summary_file = os.path.join(output_dir, "benchmark_summary.md")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(report_md)

    print("\n" + report_md + "\n")
    print(f"Benchmark summary saved to: {summary_file}")
    print(f"Detailed per-image results saved to: {results_csv}")

    return {
        'per_group': summary_rows,
        'combined': combined_rows,
        'images_analysed': len(records),
        'images_available': total_available,
        'subsampled': bool(max_per_class),
        'clean_samples': n_clean,
        'stego_samples': n_stego,
        'manifest': manifest_path,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="StegoShield Classical Detector Benchmark Runner")
    parser.add_argument("--manifest", type=str, default="data/processed/manifest_test.csv", help="Test manifest path")
    parser.add_argument("--output_dir", type=str, default="app/classical", help="Output directory")
    parser.add_argument("--max_per_class", type=int, default=None,
                        help="Subsample this many images per label/algorithm group")

    args = parser.parse_args()
    evaluate_classical_detectors(args.manifest, args.output_dir,
                                 max_per_class=args.max_per_class)
