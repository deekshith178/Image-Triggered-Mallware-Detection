"""
Command-line interface for StegoShield Evaluation Pipeline
"""

import sys
import argparse
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.dataset import StegoEvaluationDataset
from app.evaluation.detectors import AVAILABLE_DETECTORS
from app.evaluation.exclusions import load_exclusions
from app.evaluation.pipeline import EvaluationPipeline
from app.evaluation.integrity import DatasetIntegrityAuditor


def parse_args(args: List[str] = None):
    parser = argparse.ArgumentParser(
        description="StegoShield Reproducible Steganalysis Evaluation Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/processed/manifest_test.csv",
        help="Path to test manifest CSV file (e.g. manifest_test.csv, manifest_test_b64.csv)"
    )
    parser.add_argument(
        "--val_manifest",
        type=str,
        default=None,
        help="Path to validation manifest CSV for threshold tuning and calibration (untouches test set)"
    )
    parser.add_argument(
        "--detectors",
        type=str,
        default="all",
        help="Comma-separated list of detectors to evaluate, or 'all'. "
             f"Options: {', '.join(AVAILABLE_DETECTORS.keys())}, all"
    )
    parser.add_argument(
        "--max_per_class",
        type=int,
        default=None,
        help="Subsample at most this many images per (label, algorithm) group for fast benchmarking"
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="Cap total number of samples evaluated across the manifest"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible subsampling"
    )
    parser.add_argument(
        "--threshold_strategy",
        type=str,
        default="default",
        choices=["default", "max_f1", "min_pe", "target_fpr", "balanced"],
        help="Strategy to optimize decision threshold on validation data"
    )
    parser.add_argument(
        "--target_fpr",
        type=float,
        default=5.0,
        help="Target False Positive Rate percentage for 'target_fpr' threshold strategy"
    )
    parser.add_argument(
        "--uncertainty_margin",
        type=float,
        default=0.05,
        help="Uncertainty band around threshold for UNCERTAIN / abstention verdicts"
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Fit probability calibration on validation data and report calibrated metrics (Brier, ECE)"
    )
    parser.add_argument(
        "--calibration_method",
        type=str,
        default="platt",
        choices=["platt", "isotonic"],
        help="Calibration method ('platt' for Platt scaling / sigmoid, 'isotonic' for non-parametric)"
    )
    parser.add_argument(
        "--compute_ci",
        action="store_true",
        help="Compute 95%% bootstrap confidence intervals for primary metrics"
    )
    parser.add_argument(
        "--check_integrity",
        action="store_true",
        help="Run dataset integrity audit (cross-split leakage and hash duplicates) before evaluation"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="reports/evaluation",
        help="Directory to save JSON, CSV, and Markdown evaluation outputs"
    )
    parser.add_argument(
        "--srnet_weights",
        type=str,
        default="models/spatial_srnet.pt",
        help="Path to spatial SRNet checkpoint weights"
    )
    parser.add_argument(
        "--single_crop",
        action="store_true",
        help="Use single top-left crop for SRNet instead of 4-tile whole-image inference"
    )
    parser.add_argument(
        "--exclusions",
        type=str,
        default=None,
        help="Split-hygiene exclusion list for de-leaked / two-plane subsets "
             "(default data/split_exclusions.json; see app/evaluation/exclusions.py)"
    )
    parser.add_argument(
        "--no_exclusions",
        action="store_true",
        help="Report all images only, without the split-hygiene subsets"
    )

    return parser.parse_args(args)


def main(args: List[str] = None):
    parsed = parse_args(args)

    if parsed.check_integrity:
        print("Running dataset integrity audit...")
        auditor = DatasetIntegrityAuditor()
        audit_res = auditor.audit_splits()
        print(f"Dataset integrity check passed: {audit_res['passed']}")
        print(f"Total cover leakage: {audit_res['total_cover_leakage']}")
        print(f"Total hash duplicate leakage: {audit_res['total_hash_leakage']}")
        if not audit_res["passed"]:
            print(f"Error: {audit_res.get('error')}", file=sys.stderr)
            return 1

    # Determine detector list
    if parsed.detectors.strip().lower() == "all":
        selected_detectors = list(AVAILABLE_DETECTORS.keys())
    else:
        selected_detectors = [d.strip().lower() for d in parsed.detectors.split(",") if d.strip()]

    # Validate detectors
    for d in selected_detectors:
        if d not in AVAILABLE_DETECTORS:
            print(f"Error: Unknown detector '{d}'. Available: {list(AVAILABLE_DETECTORS.keys())}", file=sys.stderr)
            return 1

    # Load validation dataset if specified
    val_dataset = None
    if parsed.val_manifest:
        print(f"Loading validation manifest: {parsed.val_manifest}...")
        try:
            val_dataset = StegoEvaluationDataset(
                manifest_path=parsed.val_manifest,
                max_samples=parsed.sample_size,
                max_per_class=parsed.max_per_class,
                seed=parsed.seed,
                project_root=PROJECT_ROOT
            )
            val_summary = val_dataset.get_summary()
            print(f"Loaded validation set: {val_summary['evaluated_samples']} samples "
                  f"({val_summary['clean_count']} clean, {val_summary['stego_count']} stego).")
        except Exception as e:
            print(f"Validation Dataset Loading Error: {e}", file=sys.stderr)
            return 1

    print(f"Loading primary evaluation manifest: {parsed.manifest} (seed={parsed.seed})...")
    try:
        dataset = StegoEvaluationDataset(
            manifest_path=parsed.manifest,
            max_samples=parsed.sample_size,
            max_per_class=parsed.max_per_class,
            seed=parsed.seed,
            project_root=PROJECT_ROOT
        )
    except Exception as e:
        print(f"Dataset Loading Error: {e}", file=sys.stderr)
        return 1

    ds_summary = dataset.get_summary()
    print(f"Loaded {ds_summary['evaluated_samples']} samples "
          f"({ds_summary['clean_count']} clean, {ds_summary['stego_count']} stego).")
    if ds_summary["subsampled"]:
        print(f"Subsampled from {ds_summary['total_available_in_manifest']} available samples.")

    try:
        exclusions = None if parsed.no_exclusions else load_exclusions(parsed.exclusions)
    except Exception as e:
        print(f"Exclusion List Error: {e}", file=sys.stderr)
        return 1

    detector_kwargs = {
        "srnet": {
            "model_path": parsed.srnet_weights,
            "tiled": not parsed.single_crop
        },
        "ensemble": {
            "spatial_model_path": parsed.srnet_weights
        }
    }

    try:
        pipeline = EvaluationPipeline(
            dataset=dataset,
            detectors=selected_detectors,
            output_dir=parsed.output_dir,
            detector_kwargs=detector_kwargs,
            val_dataset=val_dataset,
            threshold_strategy=parsed.threshold_strategy,
            target_fpr=parsed.target_fpr,
            uncertainty_margin=parsed.uncertainty_margin,
            calibrate=parsed.calibrate,
            calibration_method=parsed.calibration_method,
            compute_ci=parsed.compute_ci,
            seed=parsed.seed,
            exclusions=exclusions
        )
    except Exception as e:
        print(f"Pipeline Initialization Error: {e}", file=sys.stderr)
        return 1

    pipeline.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
