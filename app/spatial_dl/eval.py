"""
Evaluation pipeline for the spatial deep-learning steganalysis branch.

Reports metrics per payload family (JavaScript, HTML-embedded JS, PowerShell, Ethereum
addresses, URL/IP) against the shared clean baseline, plus an overall figure.

Run it once per manifest to separate matched from mismatched performance:

    manifest_test.csv      matched      — same embedding variant as training
    manifest_test_b64.csv  mismatched   — base64-encoded payloads, unseen in training
    manifest_test_zip.csv  mismatched   — zip-compressed payloads, unseen in training

Refuses to run without trained weights: metrics from a randomly-initialised network look
like results but are noise.
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from app.spatial_dl.predict import load_spatial_model
from app.spatial_dl.dataset import SteganographyDataset

# Human-readable names for the payload families in archive(1).
PAYLOAD_LABELS = {
    'js': 'JavaScript',
    'html_js': 'JavaScript in HTML',
    'powershell': 'PowerShell',
    'ethereum': 'Ethereum Addresses',
    'url_ip': 'URL / IP Addresses',
}

VARIANT_LABELS = {
    'plain': 'Matched (same encoding as training)',
    'b64': 'Mismatched (base64-encoded payloads)',
    'zip': 'Mismatched (zip-compressed payloads)',
}


def _metrics(labels, preds, scores):
    """Accuracy, TPR, FPR, F1, AUC and P_E for one subset."""
    clean_mask = labels == 0
    stego_mask = labels == 1

    fpr = float(np.mean(preds[clean_mask] == 1) * 100.0) if clean_mask.any() else 0.0
    tpr = float(np.mean(preds[stego_mask] == 1) * 100.0) if stego_mask.any() else 0.0
    fnr = 100.0 - tpr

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
        # P_E, the standard steganalysis error: mean of false-alarm and miss rates.
        'p_e': float((fpr + fnr) / 200.0),
        'clean_samples': int(clean_mask.sum()),
        'stego_samples': int(stego_mask.sum()),
        'total_samples': int(len(labels)),
    }


def evaluate_spatial_model(
    test_manifest: str = "data/processed/manifest_test.csv",
    model_path: str = "models/spatial_srnet.pt",
    output_dir: str = "reports",
    batch_size: int = 8,
    num_workers: int = 4,
    threshold: float = 0.5,
    set_name: str = None,
    tiled: bool = True,
) -> dict:
    """
    Evaluate the trained spatial model against a test manifest, broken down by payload
    family and embedding variant. Returns a dict of metrics for the report generator.

    With `tiled=True` (the default) each image is covered by a grid of `img_size` tiles and
    scored by the **maximum** tile probability. The model is trained on one fixed window, so
    scoring only that window would measure how well the dataset's embedder happens to align
    with the crop rather than how well the detector detects. Tiling costs a higher false
    alarm rate — a clean image gets one chance to trip the threshold per tile — and that
    cost shows up honestly in the reported FPR.
    """
    manifest_abs = test_manifest if os.path.isabs(test_manifest) else \
        os.path.join(project_root, test_manifest)
    if not os.path.isfile(manifest_abs):
        print(f"Error: Test manifest '{manifest_abs}' does not exist.")
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # require_weights=True: evaluating an untrained net yields meaningless metrics.
    model, device, weights_loaded = load_spatial_model(model_path, device=device,
                                                       require_weights=True)
    model.eval()

    # load_spatial_model stashes the checkpoint's channel count, crop size and crop window
    # on the model, so evaluation preprocesses exactly as training did.
    in_channels = getattr(model, 'in_channels', 3)
    img_size = getattr(model, 'img_size', 256)
    crop_mode = getattr(model, 'crop_mode', 'topleft')
    arch = type(model).__name__

    test_ds = SteganographyDataset(manifest_abs, img_size=img_size, augment=False,
                                   channels=in_channels,
                                   crop_mode=crop_mode, tiled=tiled)
    if len(test_ds) == 0:
        print(f"Error: Test manifest '{manifest_abs}' contains no valid image records.")
        return {}

    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=device.type == 'cuda')

    all_labels, all_scores, all_algos, all_variants = [], [], [], []
    tiles_per_image = 1

    with torch.no_grad():
        for batch_idx, (images, labels, metadata) in enumerate(loader, 1):
            images = images.to(device, non_blocking=True)

            if images.dim() == 5:
                # (B, T, C, H, W): score every tile, keep the maximum per image.
                b, t = images.shape[:2]
                tiles_per_image = t
                flat = images.reshape(b * t, *images.shape[2:])
                tile_probs = torch.softmax(model(flat), dim=1)[:, 1]
                probs = tile_probs.reshape(b, t).max(dim=1).values.cpu().numpy()
            else:
                probs = torch.softmax(model(images), dim=1)[:, 1].cpu().numpy()

            all_labels.extend(labels.numpy())
            all_scores.extend(probs)
            all_algos.extend(metadata['algorithm'])
            all_variants.extend(metadata['variant'])

            if batch_idx % 25 == 0 or batch_idx == len(loader):
                print(f"  evaluated {len(all_labels)}/{len(test_ds)} images", flush=True)

    labels = np.array(all_labels)
    scores = np.array(all_scores)
    preds = (scores > threshold).astype(int)
    algos = np.array(all_algos)
    variants = np.array(all_variants)

    overall = _metrics(labels, preds, scores)

    # Per payload family, each measured against the same clean baseline so accuracy,
    # F1 and AUC are all well defined.
    clean_mask = labels == 0
    per_payload = {}
    for algo in sorted(set(algos[labels == 1])):
        mask = clean_mask | (algos == algo)
        per_payload[algo] = _metrics(labels[mask], preds[mask], scores[mask])

    per_variant = {}
    for variant in sorted(set(variants[labels == 1])):
        mask = clean_mask | (variants == variant)
        per_variant[variant] = _metrics(labels[mask], preds[mask], scores[mask])

    stego_variants = sorted(set(variants[labels == 1]))
    resolved_name = set_name or (VARIANT_LABELS.get(stego_variants[0], stego_variants[0])
                                 if len(stego_variants) == 1 else "Mixed")

    # --- Markdown report ---------------------------------------------------------------
    def _auc(m):
        return f"{m['auc']:.4f}" if m['auc'] is not None else "n/a"

    manifest_rel = os.path.relpath(manifest_abs, project_root).replace(os.sep, '/')
    md = [
        f"# Spatial DL Evaluation — {resolved_name}",
        "",
        f"**Model checkpoint**: `{model_path}`  ",
        f"**Architecture**: {arch}, "
        f"{in_channels}-channel input at {img_size}x{img_size}  ",
        f"**Scoring**: " + (
            f"max over {tiles_per_image} non-overlapping {img_size}x{img_size} tiles "
            f"covering the whole image (trained crop window: `{crop_mode}`)"
            if tiled else
            f"single `{crop_mode}` crop"
        ) + "  ",
        f"**Test manifest**: `{manifest_rel}` "
        f"({overall['total_samples']} images: {overall['clean_samples']} clean, "
        f"{overall['stego_samples']} stego)  ",
        f"**Decision threshold**: P(stego) > {threshold}  ",
        "",
        "## Overall",
        "",
        "| Accuracy | TPR | FPR | F1 | ROC-AUC | P_E |",
        "|---|---|---|---|---|---|",
        f"| {overall['accuracy']:.2f}% | {overall['tpr']:.2f}% | {overall['fpr']:.2f}% | "
        f"{overall['f1']:.4f} | {_auc(overall)} | {overall['p_e']:.4f} |",
    ]

    md += [
        "",
        "## By Payload Family",
        "",
        "Each row pairs that payload family's stego images with the full clean baseline.",
        "",
        "| Payload Family | Stego Images | Accuracy | TPR | FPR | F1 | ROC-AUC | P_E |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for algo, m in per_payload.items():
        md.append(
            f"| {PAYLOAD_LABELS.get(algo, algo)} | {m['stego_samples']} | "
            f"{m['accuracy']:.2f}% | {m['tpr']:.2f}% | {m['fpr']:.2f}% | {m['f1']:.4f} | "
            f"{_auc(m)} | {m['p_e']:.4f} |"
        )

    if len(per_variant) > 1:
        md += [
            "",
            "## By Embedding Variant",
            "",
            "| Variant | Stego Images | Accuracy | TPR | FPR | F1 | ROC-AUC | P_E |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for variant, m in per_variant.items():
            md.append(
                f"| {VARIANT_LABELS.get(variant, variant)} | {m['stego_samples']} | "
                f"{m['accuracy']:.2f}% | {m['tpr']:.2f}% | {m['fpr']:.2f}% | "
                f"{m['f1']:.4f} | {_auc(m)} | {m['p_e']:.4f} |"
            )

    baseline = max(overall['clean_samples'], overall['stego_samples']) / \
        overall['total_samples'] * 100.0
    md += [
        "",
        f"> **Majority-class baseline for this manifest: {baseline:.2f}%.** Accuracy below "
        f"this figure means the detector is worse than always guessing the larger class. "
        f"ROC-AUC and P_E are the imbalance-robust numbers to quote.",
    ]

    report_md = "\n".join(md)

    out_dir_abs = output_dir if os.path.isabs(output_dir) else \
        os.path.join(project_root, output_dir)
    os.makedirs(out_dir_abs, exist_ok=True)
    stem = os.path.splitext(os.path.basename(manifest_abs))[0].replace('manifest_', '')
    md_file = os.path.join(out_dir_abs, f"spatial_eval_{stem}.md")
    json_file = os.path.join(out_dir_abs, f"spatial_eval_{stem}.json")

    results = {
        'set_name': resolved_name,
        'manifest': manifest_rel,
        'model_path': model_path,
        'arch': arch,
        'in_channels': in_channels,
        'img_size': img_size,
        'crop_mode': crop_mode,
        'tiled': tiled,
        'tiles_per_image': tiles_per_image,
        'threshold': threshold,
        'weights_loaded': weights_loaded,
        'majority_baseline_pct': baseline,
        'overall': overall,
        'per_payload': per_payload,
        'per_variant': per_variant,
    }

    with open(md_file, 'w', encoding='utf-8') as f:
        f.write(report_md)
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print("\n" + report_md + "\n")
    print(f"Spatial DL evaluation saved to: {md_file}")
    print(f"Machine-readable metrics:      {json_file}")

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Spatial DL evaluation runner")
    parser.add_argument("--test_manifest", type=str, default="data/processed/manifest_test.csv")
    parser.add_argument("--model_path", type=str, default="models/spatial_srnet.pt")
    parser.add_argument("--output_dir", type=str, default="reports")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Images per batch. With tiled scoring each image expands to "
                             "several tiles, so this is not the tensor batch size.")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--single_crop", action="store_true",
                        help="Score one crop per image instead of tiling the whole image. "
                             "Faster, but the result then depends on where the payload sits.")
    parser.add_argument("--set_name", type=str, default=None,
                        help="Override the evaluation set label in the report heading")

    args = parser.parse_args()
    evaluate_spatial_model(
        test_manifest=args.test_manifest,
        model_path=args.model_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        threshold=args.threshold,
        set_name=args.set_name,
        tiled=not args.single_crop,
    )
