"""
Full System Evaluation Harness for StegoShield Ensemble Detector

Evaluates the multi-branch ensemble (Classical + Spatial SRNet + JPEGNet) across test split
manifests. Calculates Accuracy, TPR, FPR, F1 Score, ROC-AUC, and Detection Error Rate (P_E).

Per-payload-family rows are computed against the shared clean baseline. Scoring a
single-class subset on its own makes accuracy collapse into TPR and leaves ROC-AUC
undefined — the previous version filled that hole with a hardcoded 0.5, which reads as a
measurement but isn't one.
"""

import os
import sys
import csv
import json
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.ensemble.fusion import EnsembleDetector

PAYLOAD_LABELS = {
    'js': 'JavaScript',
    'html_js': 'JavaScript in HTML',
    'powershell': 'PowerShell',
    'ethereum': 'Ethereum Addresses',
    'url_ip': 'URL / IP Addresses',
}


def _resolve(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(project_root, path))


def _metrics(labels, preds, scores):
    """Accuracy, TPR, FPR, F1, AUC and P_E for one subset. AUC is None when undefined."""
    clean_mask = labels == 0
    stego_mask = labels == 1

    fpr = float(np.mean(preds[clean_mask] == 1) * 100.0) if clean_mask.any() else 0.0
    tpr = float(np.mean(preds[stego_mask] == 1) * 100.0) if stego_mask.any() else 0.0

    try:
        auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else None
    except ValueError:
        auc = None

    return {
        'accuracy': float(accuracy_score(labels, preds) * 100.0),
        'tpr': tpr,
        'fpr': fpr,
        'f1': float(f1_score(labels, preds, zero_division=0)),
        'auc': auc,
        'p_e': float(0.5 * (fpr / 100.0) + 0.5 * (1.0 - tpr / 100.0)),
        'clean_samples': int(clean_mask.sum()),
        'stego_samples': int(stego_mask.sum()),
        'total_samples': int(len(labels)),
    }


def evaluate_ensemble_system(
    test_manifest: str = "data/processed/manifest_test.csv",
    output_dir: str = "app/ensemble",
    max_per_class: int = None,
    seed: int = 0,
) -> dict:
    """
    Run complete system evaluation harness on a test split manifest.

    `max_per_class` subsamples each (label, algorithm) group; the full ensemble runs SRNet,
    three classical estimators and a Grad-CAM pass per image, so the whole test split is
    expensive. Any subsampling is printed and returned so the report can state it.
    """
    os.makedirs(output_dir, exist_ok=True)

    manifest_abs = _resolve(test_manifest)
    if not os.path.isfile(manifest_abs):
        print(f"Error: Test manifest '{manifest_abs}' does not exist.")
        return {}

    detector = EnsembleDetector()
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
    print(f"Running Ensemble Detector system evaluation on {len(records)} test samples...")

    labels, scores, verdicts, algos, variants = [], [], [], [], []
    degraded_any = False
    rows = []

    for idx, rec in enumerate(records, 1):
        res = detector.analyze(rec['_abs'])
        pred_label = 1 if res['verdict'] == 'STEGO_DETECTED' else 0
        degraded_any = degraded_any or bool(res.get('degraded'))

        labels.append(int(rec['label']))
        scores.append(res['confidence'])
        verdicts.append(pred_label)
        algos.append(rec['algorithm'])
        variants.append(rec.get('variant', ''))

        rows.append({
            'rel_path': rec.get('rel_path', rec.get('abs_path', '')),
            'label': int(rec['label']),
            'algorithm': rec['algorithm'],
            'variant': rec.get('variant', ''),
            'verdict': res['verdict'],
            'confidence': res['confidence'],
            'classical_payload': res['branch_results']['classical']['estimated_payload'],
            'spatial_score': res['branch_results']['spatial_dl']['score'],
            'latency_ms': res['latency_ms'],
        })

        if idx % 50 == 0 or idx == len(records):
            print(f"  {idx}/{len(records)} images analysed", flush=True)

    if not labels:
        print("Error: no readable images in the manifest.")
        return {}

    labels = np.array(labels)
    scores = np.array(scores)
    verdicts = np.array(verdicts)
    algos = np.array(algos)

    if degraded_any:
        print("\nWARNING: the ensemble ran in DEGRADED mode — no trained spatial checkpoint "
              "was found, so these numbers reflect the classical branch alone.\n", flush=True)

    overall = _metrics(labels, verdicts, scores)

    # Each payload family against the shared clean baseline.
    clean_mask = labels == 0
    eval_stats = {}
    for algo in sorted(set(algos[labels == 1])):
        mask = clean_mask | (algos == algo)
        eval_stats[algo] = _metrics(labels[mask], verdicts[mask], scores[mask])

    # Clean-only false-alarm rate, reported separately since TPR is undefined there.
    clean_only = {
        'total_samples': int(clean_mask.sum()),
        'fpr': float(np.mean(verdicts[clean_mask] == 1) * 100.0) if clean_mask.any() else 0.0,
    }

    baseline = max(overall['clean_samples'], overall['stego_samples']) / \
        overall['total_samples'] * 100.0

    def _auc(m):
        return f"{m['auc']:.4f}" if m['auc'] is not None else "n/a"

    md_lines = [
        "# StegoShield — Full Ensemble System Evaluation Summary",
        "",
        f"**Evaluation Target**: `{test_manifest}` ({len(labels)} images: "
        f"{overall['clean_samples']} clean, {overall['stego_samples']} stego"
        + (f"; subsampled from {total_available}" if max_per_class else "") + ")  ",
        f"**Overall Accuracy**: `{overall['accuracy']:.2f}%` | "
        f"**Overall F1**: `{overall['f1']:.4f}` | "
        f"**Overall ROC-AUC**: `{_auc(overall)}` | "
        f"**Overall P_E**: `{overall['p_e']:.4f}`  ",
        f"**Majority-class baseline**: `{baseline:.2f}%`  ",
        "",
    ]

    if degraded_any:
        md_lines += [
            "> **DEGRADED RUN.** No trained spatial checkpoint was present, so the deep "
            "branch was excluded from fusion and these figures describe the classical "
            "branch only. Train a model with `python -m app.spatial_dl.train` and re-run "
            "before quoting these as system results.",
            "",
        ]

    md_lines += [
        "Each payload-family row below is scored against the full clean baseline, so "
        "accuracy, FPR and ROC-AUC are all well defined.",
        "",
        "| Category / Payload Family | Stego Images | Accuracy (%) | TPR (%) | FPR (%) | F1 Score | P_E | ROC-AUC |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for algo, stat in eval_stats.items():
        category = PAYLOAD_LABELS.get(algo, algo)
        md_lines.append(
            f"| **{category}** | {stat['stego_samples']} | {stat['accuracy']:.2f}% | "
            f"{stat['tpr']:.2f}% | {stat['fpr']:.2f}% | {stat['f1']:.4f} | "
            f"{stat['p_e']:.4f} | {_auc(stat)} |"
        )

    md_lines.append(
        f"| **OVERALL SYSTEM** | **{overall['stego_samples']}** | "
        f"**{overall['accuracy']:.2f}%** | **{overall['tpr']:.2f}%** | "
        f"**{overall['fpr']:.2f}%** | **{overall['f1']:.4f}** | "
        f"**{overall['p_e']:.4f}** | **{_auc(overall)}** |"
    )

    md_lines += [
        "",
        f"Clean-cover false-alarm rate over {clean_only['total_samples']} images: "
        f"**{clean_only['fpr']:.2f}%**.",
    ]

    report_md = "\n".join(md_lines)
    summary_file = os.path.join(output_dir, "ensemble_evaluation_results.md")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(report_md)

    detail_csv = os.path.join(output_dir, "ensemble_evaluation_detail.csv")
    if rows:
        with open(detail_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    results = {
        'overall': overall,
        'per_algorithm': eval_stats,
        'clean_only': clean_only,
        'majority_baseline_pct': baseline,
        'degraded': degraded_any,
        'images_analysed': int(len(labels)),
        'images_available': int(total_available),
        'subsampled': bool(max_per_class),
        'manifest': test_manifest,
        'mean_latency_ms': float(np.mean([r['latency_ms'] for r in rows])) if rows else 0.0,
    }

    with open(os.path.join(output_dir, "ensemble_evaluation_results.json"), 'w',
              encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print("\n" + report_md + "\n")
    print(f"Full system evaluation results saved to: {summary_file}")
    print(f"Per-image detail saved to:               {detail_csv}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="StegoShield Full System Evaluation Runner")
    parser.add_argument("--test_manifest", type=str, default="data/processed/manifest_test.csv")
    parser.add_argument("--output_dir", type=str, default="app/ensemble")
    parser.add_argument("--max_per_class", type=int, default=None,
                        help="Subsample this many images per label/algorithm group")

    args = parser.parse_args()
    evaluate_ensemble_system(args.test_manifest, args.output_dir,
                             max_per_class=args.max_per_class)
