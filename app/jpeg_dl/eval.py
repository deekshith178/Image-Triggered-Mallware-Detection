"""
Evaluation Runner for JPEG/DCT Steganalysis Branch

Evaluates JPEGNet scores on a test manifest, per payload family against the shared clean
baseline.

Returns `{'skipped': True, ...}` rather than metrics when the branch cannot be honestly
evaluated — no trained checkpoint, or a manifest that isn't JPEG-domain. The archive(1)
dataset is 100% PNG, so on this project that skip is the expected outcome, and the report
generator states it as a documented limitation instead of printing invented numbers.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.jpeg_dl.predict import load_jpeg_model
from app.jpeg_dl.train import _jpeg_fraction
from app.spatial_dl.dataset import SteganographyDataset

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


def evaluate_jpeg_model(
    test_manifest: str = "data/processed/manifest_test.csv",
    model_path: str = "models/jpeg_dl.pt",
    output_dir: str = "app/jpeg_dl",
    batch_size: int = 32,
    num_workers: int = 4,
    threshold: float = 0.5,
    allow_non_jpeg: bool = False,
) -> dict:
    """
    Evaluate JPEGNet against a test manifest. Skips rather than fabricating metrics when
    the branch is not honestly evaluable.
    """
    os.makedirs(_resolve(output_dir), exist_ok=True)

    manifest_abs = _resolve(test_manifest)
    if not os.path.isfile(manifest_abs):
        print(f"Error: Test manifest '{manifest_abs}' does not exist.")
        return {'skipped': True, 'reason': 'test manifest not found'}

    model_abs = _resolve(model_path)
    if not os.path.isfile(model_abs):
        msg = (f"No trained JPEG checkpoint at '{model_path}'. Skipping JPEG branch "
               f"evaluation — an untrained network would yield meaningless metrics.")
        print(msg)
        return {'skipped': True, 'reason': 'no trained checkpoint', 'detail': msg}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, device, weights_loaded = load_jpeg_model(model_path, device=device,
                                                    require_weights=True)
    model.eval()

    in_channels = getattr(model, 'in_channels', 1)
    img_size = getattr(model, 'img_size', 256)

    test_ds = SteganographyDataset(manifest_abs, img_size=img_size, augment=False,
                                   channels=in_channels)
    if len(test_ds) == 0:
        print(f"Error: Test manifest '{manifest_abs}' contains no valid image records.")
        return {'skipped': True, 'reason': 'test manifest empty'}

    jpeg_frac = _jpeg_fraction(test_ds)
    if jpeg_frac < 0.5 and not allow_non_jpeg:
        msg = (f"Only {jpeg_frac * 100:.1f}% of '{test_manifest}' is JPEG. JPEGNet detects "
               f"quantised-DCT-coefficient embedding, so metrics measured on spatial-domain "
               f"PNG images would not describe JPEG steganalysis. Skipping.")
        print(msg)
        return {'skipped': True, 'reason': 'manifest is not JPEG-domain',
                'jpeg_fraction': jpeg_frac, 'detail': msg}

    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == 'cuda')

    all_labels, all_scores, all_algos = [], [], []

    with torch.no_grad():
        for batch_idx, (images, labels, metadata) in enumerate(loader, 1):
            images = images.to(device, non_blocking=True)
            probs = torch.softmax(model(images), dim=1)[:, 1].cpu().numpy()

            all_labels.extend(labels.numpy())
            all_scores.extend(probs)
            all_algos.extend(metadata['algorithm'])

            if batch_idx % 25 == 0 or batch_idx == len(loader):
                print(f"  evaluated {len(all_labels)}/{len(test_ds)} images", flush=True)

    labels = np.array(all_labels)
    scores = np.array(all_scores)
    preds = (scores > threshold).astype(int)
    algos = np.array(all_algos)

    overall = _metrics(labels, preds, scores)
    clean_mask = labels == 0
    eval_stats = {}
    for algo in sorted(set(algos[labels == 1])):
        mask = clean_mask | (algos == algo)
        eval_stats[algo] = _metrics(labels[mask], preds[mask], scores[mask])

    baseline = max(overall['clean_samples'], overall['stego_samples']) / \
        overall['total_samples'] * 100.0

    def _auc(m):
        return f"{m['auc']:.4f}" if m['auc'] is not None else "n/a"

    md_lines = [
        "# StegoShield — JPEG/DCT Branch Evaluation Summary",
        "",
        f"**Model Checkpoint**: `{model_path}`  ",
        f"**Architecture**: JPEGNet, {in_channels}-channel input at {img_size}x{img_size}  ",
        f"**Evaluation Target**: `{test_manifest}` ({overall['total_samples']} images: "
        f"{overall['clean_samples']} clean, {overall['stego_samples']} stego)  ",
        f"**JPEG share of manifest**: {jpeg_frac * 100:.1f}%  ",
        f"**Majority-class baseline**: {baseline:.2f}%  ",
        "",
        "| Payload Family | Stego Images | Accuracy (%) | TPR (%) | FPR (%) | F1 Score | P_E | ROC-AUC |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for algo, stat in eval_stats.items():
        md_lines.append(
            f"| **{PAYLOAD_LABELS.get(algo, algo)}** | {stat['stego_samples']} | "
            f"{stat['accuracy']:.2f}% | {stat['tpr']:.2f}% | {stat['fpr']:.2f}% | "
            f"{stat['f1']:.4f} | {stat['p_e']:.4f} | {_auc(stat)} |"
        )

    md_lines.append(
        f"| **OVERALL** | **{overall['stego_samples']}** | **{overall['accuracy']:.2f}%** | "
        f"**{overall['tpr']:.2f}%** | **{overall['fpr']:.2f}%** | **{overall['f1']:.4f}** | "
        f"**{overall['p_e']:.4f}** | **{_auc(overall)}** |"
    )

    report_md = "\n".join(md_lines)
    out_dir_abs = _resolve(output_dir)
    summary_file = os.path.join(out_dir_abs, "jpeg_evaluation_results.md")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write(report_md)

    results = {
        'skipped': False,
        'manifest': test_manifest,
        'model_path': model_path,
        'in_channels': in_channels,
        'img_size': img_size,
        'threshold': threshold,
        'weights_loaded': weights_loaded,
        'jpeg_fraction': jpeg_frac,
        'majority_baseline_pct': baseline,
        'overall': overall,
        'per_payload': eval_stats,
    }

    with open(os.path.join(out_dir_abs, "jpeg_evaluation_results.json"), 'w',
              encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print("\n" + report_md + "\n")
    print(f"JPEG DL evaluation results saved to: {summary_file}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="JPEGNet Evaluation Runner")
    parser.add_argument("--test_manifest", type=str, default="data/processed/manifest_test.csv")
    parser.add_argument("--model_path", type=str, default="models/jpeg_dl.pt")
    parser.add_argument("--output_dir", type=str, default="app/jpeg_dl")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--allow_non_jpeg", action="store_true",
                        help="Evaluate even on a non-JPEG manifest (metrics will not "
                             "describe JPEG steganalysis)")

    args = parser.parse_args()
    evaluate_jpeg_model(
        test_manifest=args.test_manifest,
        model_path=args.model_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        threshold=args.threshold,
        allow_non_jpeg=args.allow_non_jpeg,
    )
