"""
Tests for the StegoShield Evaluation Pipeline

Verifies:
- Metric calculations (accuracy, precision, recall, F1, ROC-AUC, FPR, FNR, P_E, MAE, latency)
- Edge cases (single-class, zero division, constant predictions, NaN scores)
- Dataset interface, metadata extraction, payload binning, and label handling
- Reproducibility of subsampling with random seeds
- Error handling for missing manifests, missing checkpoints, and unreadable images
- End-to-end pipeline execution and output artifact generation
"""

import os
import json
import tempfile
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

from app.evaluation.metrics import (
    compute_confusion_matrix,
    compute_roc_auc,
    compute_latency_metrics,
    compute_classification_metrics,
    compute_roc_curve_data,
    compute_precision_recall_curve_data,
    compute_bootstrap_ci
)
from app.evaluation.dataset import (
    StegoEvaluationDataset,
    DatasetManifestError,
    DatasetImageError,
    bin_payload_rate,
    resolve_image_path
)
from app.evaluation.detectors import (
    BaseDetectorAdapter,
    ChiSquareDetectorAdapter,
    RSAnalysisDetectorAdapter,
    SPADetectorAdapter,
    SRNetDetectorAdapter,
    EnsembleDetectorAdapter,
    get_detector,
    AVAILABLE_DETECTORS,
    DetectorError,
    DetectorModelError,
    DetectorImageError
)
from app.evaluation.integrity import DatasetIntegrityAuditor
from app.evaluation.thresholding import (
    ThresholdOptimizer,
    apply_decision_rule,
    compute_abstention_evaluation,
    save_threshold_config,
    load_threshold_config
)
from app.evaluation.calibration import (
    ProbabilityCalibrator,
    compute_brier_score,
    compute_ece
)
from app.evaluation.pipeline import EvaluationPipeline


# --- 1. Metric Calculations Tests ---

def test_metrics_perfect_predictions():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    y_scores = [0.1, 0.2, 0.8, 0.9]

    res = compute_classification_metrics(y_true, y_pred, y_scores)
    assert res["accuracy"] == 100.0
    assert res["precision"] == 100.0
    assert res["recall"] == 100.0
    assert res["false_positive_rate"] == 0.0
    assert res["false_negative_rate"] == 0.0
    assert res["f1_score"] == 1.0
    assert res["p_e"] == 0.0
    assert res["roc_auc"] == 1.0
    assert res["confusion_matrix"] == {"tp": 2, "fp": 0, "tn": 2, "fn": 0}


def test_metrics_inverted_predictions():
    y_true = [0, 0, 1, 1]
    y_pred = [1, 1, 0, 0]
    y_scores = [0.9, 0.8, 0.2, 0.1]

    res = compute_classification_metrics(y_true, y_pred, y_scores)
    assert res["accuracy"] == 0.0
    assert res["precision"] == 0.0
    assert res["recall"] == 0.0
    assert res["false_positive_rate"] == 100.0
    assert res["false_negative_rate"] == 100.0
    assert res["f1_score"] == 0.0
    assert res["p_e"] == 1.0
    assert res["roc_auc"] == 0.0
    assert res["confusion_matrix"] == {"tp": 0, "fp": 2, "tn": 0, "fn": 2}


def test_metrics_single_class_clean_only():
    y_true = [0, 0, 0, 0]
    y_pred = [0, 0, 1, 0]
    y_scores = [0.1, 0.2, 0.6, 0.1]

    res = compute_classification_metrics(y_true, y_pred, y_scores)
    assert res["clean_count"] == 4
    assert res["stego_count"] == 0
    assert res["accuracy"] == 75.0
    assert res["false_positive_rate"] == 25.0
    # Recall and FNR are undefined when there are no positive samples
    assert res["recall"] == 0.0
    assert res["false_negative_rate"] is None
    # ROC-AUC is undefined for single-class
    assert res["roc_auc"] is None
    assert res["confusion_matrix"] == {"tp": 0, "fp": 1, "tn": 3, "fn": 0}


def test_metrics_single_class_stego_only():
    y_true = [1, 1, 1, 1]
    y_pred = [1, 1, 0, 1]
    y_scores = [0.8, 0.7, 0.3, 0.9]

    res = compute_classification_metrics(y_true, y_pred, y_scores)
    assert res["clean_count"] == 0
    assert res["stego_count"] == 4
    assert res["accuracy"] == 75.0
    assert res["recall"] == 75.0
    assert res["false_negative_rate"] == 25.0
    assert res["false_positive_rate"] is None
    assert res["roc_auc"] is None
    assert res["confusion_matrix"] == {"tp": 3, "fp": 0, "tn": 0, "fn": 1}


def test_metrics_constant_scores_roc_auc():
    y_true = [0, 0, 1, 1]
    y_scores = [0.5, 0.5, 0.5, 0.5]
    auc = compute_roc_auc(np.array(y_true), np.array(y_scores))
    assert auc == 0.5


def test_metrics_nan_scores_roc_auc():
    y_true = [0, 0, 1, 1]
    y_scores = [0.1, np.nan, 0.8, 0.9]
    auc = compute_roc_auc(np.array(y_true), np.array(y_scores))
    assert auc is None


def test_metrics_empty_inputs():
    res = compute_classification_metrics([], [])
    assert res["sample_count"] == 0
    assert res["accuracy"] is None
    assert res["roc_auc"] is None


def test_metrics_payload_mae():
    y_true = [0, 1, 1]
    y_pred = [0, 1, 1]
    payload_true = [0.0, 0.10, 0.20]
    payload_pred = [0.0, 0.12, 0.18]

    res = compute_classification_metrics(
        y_true, y_pred, payload_true=payload_true, payload_pred=payload_pred
    )
    # Errors: |0.0 - 0.0| = 0.0, |0.12 - 0.10| = 0.02, |0.18 - 0.20| = 0.02 -> mean = 0.04/3 = 0.01333
    assert res["mae_payload"] == pytest.approx(0.01333, abs=1e-4)


def test_latency_metrics():
    latencies = [10.0, 20.0, 30.0]
    metrics = compute_latency_metrics(latencies)
    assert metrics["mean_ms"] == 20.0
    assert metrics["median_ms"] == 20.0
    assert metrics["min_ms"] == 10.0
    assert metrics["max_ms"] == 30.0
    assert metrics["total_ms"] == 60.0
    assert metrics["throughput_fps"] == 50.0  # 3 samples / 0.060 seconds = 50 fps

    empty_metrics = compute_latency_metrics([])
    assert empty_metrics["mean_ms"] is None
    assert empty_metrics["throughput_fps"] is None


# --- 2. Dataset Interface & Label Handling Tests ---

@pytest.fixture
def mock_dataset(tmp_path):
    """Create a temporary dataset with images and manifest for testing."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    records = []
    # Create 4 clean images (50x50 PNG)
    for i in range(4):
        fn = f"clean_{i:04d}.png"
        img = Image.new("RGB", (50, 50), color=(100 + i * 10, 120, 130))
        img_p = img_dir / fn
        img.save(img_p)
        records.append({
            "rel_path": str(img_p),
            "label": 0,
            "algorithm": "clean",
            "variant": "clean",
            "payload_bpp": 0.0,
            "cover_id": f"cov_{i:04d}"
        })

    # Create 4 stego images (50x50 PNG) across 2 algorithms
    algos = ["js", "powershell"]
    for i in range(4):
        fn = f"stego_{i:04d}.png"
        img = Image.new("RGB", (50, 50), color=(150 + i * 10, 120, 130))
        img_p = img_dir / fn
        img.save(img_p)
        records.append({
            "rel_path": str(img_p),
            "label": 1,
            "algorithm": algos[i % 2],
            "variant": "plain",
            "payload_bpp": 0.05 * (i + 1),
            "cover_id": f"cov_{i:04d}"
        })

    manifest_path = tmp_path / "manifest.csv"
    pd.DataFrame(records).to_csv(manifest_path, index=False)
    return manifest_path, tmp_path


def test_dataset_loading_and_metadata(mock_dataset):
    manifest_path, root = mock_dataset
    dataset = StegoEvaluationDataset(manifest_path, project_root=root)

    assert len(dataset) == 8
    summary = dataset.get_summary()
    assert summary["clean_count"] == 4
    assert summary["stego_count"] == 4
    assert summary["majority_baseline_accuracy"] == 50.0

    item = dataset[0]
    assert item["label"] == 0
    assert item["algorithm"] == "clean"
    assert item["format"] == "PNG"
    assert item["payload_bin"] == "0.0 bpp (clean)"


def test_bin_payload_rate():
    assert bin_payload_rate(None) == "unknown"
    assert bin_payload_rate(0.0) == "0.0 bpp (clean)"
    assert bin_payload_rate(0.005) == "< 0.01 bpp (micro-payload)"
    assert bin_payload_rate(0.03) == "0.01 - 0.05 bpp (low)"
    assert bin_payload_rate(0.08) == "0.05 - 0.12 bpp (medium)"
    assert bin_payload_rate(0.15) == ">= 0.12 bpp (high)"


def test_missing_manifest_error():
    with pytest.raises(DatasetManifestError):
        StegoEvaluationDataset("non_existent_manifest.csv")


def test_missing_image_files_error(tmp_path):
    manifest_path = tmp_path / "broken_manifest.csv"
    pd.DataFrame([
        {"rel_path": "missing_1.png", "label": 0},
        {"rel_path": "missing_2.png", "label": 1}
    ]).to_csv(manifest_path, index=False)

    with pytest.raises(DatasetImageError):
        StegoEvaluationDataset(manifest_path, project_root=tmp_path)


# --- 3. Reproducibility & Subsampling Tests ---

def test_subsampling_reproducibility(mock_dataset):
    manifest_path, root = mock_dataset

    # Run 1 with seed 42
    ds1 = StegoEvaluationDataset(manifest_path, max_samples=4, seed=42, project_root=root)
    paths1 = [item["rel_path"] for item in ds1]

    # Run 2 with same seed 42
    ds2 = StegoEvaluationDataset(manifest_path, max_samples=4, seed=42, project_root=root)
    paths2 = [item["rel_path"] for item in ds2]

    # Must be identical
    assert paths1 == paths2

    # Run 3 with different seed 99
    ds3 = StegoEvaluationDataset(manifest_path, max_samples=4, seed=99, project_root=root)
    paths3 = [item["rel_path"] for item in ds3]
    # At least some difference expected with different seed
    assert len(paths1) == 4
    assert len(paths3) == 4


def test_max_per_class_subsampling(mock_dataset):
    manifest_path, root = mock_dataset
    # There are 4 clean, 2 js, 2 powershell
    # With max_per_class=1: 1 clean, 1 js, 1 powershell = 3 samples total
    ds = StegoEvaluationDataset(manifest_path, max_per_class=1, seed=42, project_root=root)
    assert len(ds) == 3
    labels = [item["label"] for item in ds]
    assert labels.count(0) == 1
    assert labels.count(1) == 2


# --- 4. Detector Adapters & Error Handling Tests ---

def test_detector_factory_invalid_name():
    with pytest.raises(ValueError) as exc:
        get_detector("invalid_detector_xyz")
    assert "Unknown detector" in str(exc.value)


def test_srnet_missing_checkpoint_error(tmp_path):
    missing_weights = tmp_path / "no_model.pt"
    with pytest.raises(DetectorModelError) as exc:
        SRNetDetectorAdapter(model_path=missing_weights)
    assert "not found" in str(exc.value)


def test_ensemble_missing_checkpoint_error(tmp_path):
    missing_weights = tmp_path / "no_model.pt"
    with pytest.raises(DetectorModelError) as exc:
        EnsembleDetectorAdapter(spatial_model_path=missing_weights, require_spatial=True)
    assert "does not exist" in str(exc.value)


def test_classical_detector_corrupt_image(tmp_path):
    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_text("not an image")

    adapter = ChiSquareDetectorAdapter()
    with pytest.raises(DetectorImageError):
        adapter.predict(corrupt_file)


# --- 5. End-to-End Pipeline Execution on Mock Dataset ---

class MockFastDetector(BaseDetectorAdapter):
    """Mock detector that detects stego with 75% accuracy."""
    def __init__(self, name="mock_det"):
        super().__init__(name)

    def predict(self, image_path):
        is_stego = "stego" in str(image_path)
        pred = 1 if is_stego else 0
        return {
            "score": 0.85 if is_stego else 0.15,
            "prediction": pred,
            "estimated_payload": 0.05 if is_stego else 0.0,
            "latency_ms": 1.2,
            "raw": {"status": "ok"}
        }


def test_pipeline_execution_and_artifacts(mock_dataset, tmp_path):
    manifest_path, root = mock_dataset
    dataset = StegoEvaluationDataset(manifest_path, project_root=root)
    out_dir = tmp_path / "eval_out"

    det = MockFastDetector("mock_test")
    pipeline = EvaluationPipeline(
        dataset=dataset,
        detectors=[det],
        output_dir=out_dir
    )

    results = pipeline.run()

    # Check files created
    assert (out_dir / "predictions.csv").is_file()
    assert (out_dir / "evaluation_results.json").is_file()
    assert (out_dir / "evaluation_report.md").is_file()

    # Check returned data structure
    assert "execution" in results
    assert "detectors" in results
    assert "mock_test" in results["detectors"]

    mock_metrics = results["detectors"]["mock_test"]["overall"]
    assert mock_metrics["accuracy"] == 100.0
    assert mock_metrics["precision"] == 100.0
    assert mock_metrics["recall"] == 100.0
    assert mock_metrics["confusion_matrix"] == {"tp": 4, "fp": 0, "tn": 4, "fn": 0}

    # Verify CSV content
    pred_df = pd.read_csv(out_dir / "predictions.csv")
    assert len(pred_df) == 8
    assert "mock_test_pred" in pred_df.columns
    assert "mock_test_score" in pred_df.columns
    assert "mock_test_latency_ms" in pred_df.columns


# --- 6. Curve Generation & Bootstrap CI Tests ---

def test_roc_and_pr_curve_data():
    y_true = [0, 0, 1, 1]
    y_scores = [0.1, 0.4, 0.6, 0.9]

    roc = compute_roc_curve_data(y_true, y_scores)
    assert roc["valid"] is True
    assert len(roc["fpr"]) > 0
    assert len(roc["tpr"]) > 0
    assert roc["roc_auc"] == 1.0

    pr = compute_precision_recall_curve_data(y_true, y_scores)
    assert pr["valid"] is True
    assert len(pr["precision"]) > 0
    assert len(pr["recall"]) > 0
    assert pr["average_precision"] is not None


def test_roc_curve_invalid_single_class():
    y_true = [0, 0, 0]
    y_scores = [0.1, 0.2, 0.3]
    roc = compute_roc_curve_data(y_true, y_scores)
    assert roc["valid"] is False
    assert roc["roc_auc"] is None


def test_bootstrap_ci_bounds():
    y_true = [0] * 20 + [1] * 20
    y_pred = [0] * 18 + [1] * 2 + [0] * 3 + [1] * 17
    y_scores = [0.1] * 18 + [0.8] * 2 + [0.2] * 3 + [0.9] * 17

    cis = compute_bootstrap_ci(y_true, y_pred, y_scores, n_bootstraps=200, ci_level=0.95, seed=42)
    assert "accuracy" in cis
    assert "f1_score" in cis
    assert "false_positive_rate" in cis
    assert "p_e" in cis

    acc_ci = cis["accuracy"]
    assert 0.0 <= acc_ci["ci_lower"] <= acc_ci["point"] <= acc_ci["ci_upper"] <= 100.0


# --- 7. Dataset Integrity & Duplicate Detection Tests ---

def test_integrity_auditor_clean_manifests(tmp_path):
    # Create non-overlapping clean and stego images for 2 splits
    for split in ["train", "val"]:
        img_dir = tmp_path / split
        img_dir.mkdir()
        recs = []
        for i in range(2):
            img_p = img_dir / f"img_{split}_{i}.png"
            color_offset = 100 if split == "val" else 10
            Image.new("RGB", (32, 32), color=(color_offset + i * 20, 50, 70)).save(img_p)
            recs.append({
                "rel_path": str(img_p),
                "label": i,
                "cover_id": f"{split}_cov_{i}"
            })
        pd.DataFrame(recs).to_csv(tmp_path / f"manifest_{split}.csv", index=False)

    auditor = DatasetIntegrityAuditor(manifest_dir=tmp_path)
    res = auditor.audit_splits(split_names=("train", "val"), sample_hash_limit=10)
    assert res["passed"] is True
    assert res["total_cover_leakage"] == 0
    assert res["total_hash_leakage"] == 0


def test_integrity_auditor_detects_leakage(tmp_path):
    # Create overlapping cover_id across train and val
    for split in ["train", "val"]:
        img_dir = tmp_path / split
        img_dir.mkdir()
        recs = [
            {"rel_path": str(img_dir / f"{split}.png"), "label": 0, "cover_id": "SHARED_COVER"}
        ]
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(img_dir / f"{split}.png")
        pd.DataFrame(recs).to_csv(tmp_path / f"manifest_{split}.csv", index=False)

    auditor = DatasetIntegrityAuditor(manifest_dir=tmp_path)
    res = auditor.audit_splits(split_names=("train", "val"), sample_hash_limit=10)
    assert res["passed"] is False
    assert res["total_cover_leakage"] == 1


# --- 8. Validation Threshold Selection & Abstention Tests ---

def test_threshold_optimizer_strategies():
    y_val_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_val_scores = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]

    optimizer = ThresholdOptimizer(y_val_true, y_val_scores)
    max_f1_res = optimizer.select_threshold(strategy="max_f1")
    assert 0.4 < max_f1_res["selected_threshold"] < 0.7
    assert max_f1_res["val_metrics"]["f1_score"] == 1.0

    target_fpr_res = optimizer.select_threshold(strategy="target_fpr", target_fpr=0.0)
    assert target_fpr_res["val_metrics"]["fpr"] == 0.0

    min_pe_res = optimizer.select_threshold(strategy="min_pe")
    assert min_pe_res["val_metrics"]["p_e"] == 0.0

    comparison = optimizer.compare_strategies()
    assert len(comparison) == 6
    assert all("strategy_label" in r and "threshold" in r and "accuracy" in r for r in comparison)
    assert target_fpr_res["target_met"] is True
    assert "note" not in target_fpr_res
    assert max_f1_res["target_met"] is None


def test_threshold_optimizer_target_fpr_infeasible_saturated():
    # Saturated detector (chi-square on the full split): every clean and most stego scores are 1.0,
    # so even the highest threshold flags every clean image.
    y_val_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_val_scores = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.98]

    optimizer = ThresholdOptimizer(y_val_true, y_val_scores)
    res = optimizer.select_threshold(strategy="target_fpr", target_fpr=0.0)

    assert res["target_met"] is False
    assert res["min_achievable_fpr"] == 100.0
    assert "INFEASIBLE" in res["note"]
    # Ties on FPR break toward the most conservative threshold, not the first candidate (0.0)
    assert res["selected_threshold"] == 1.0
    assert res["val_metrics"]["fpr"] == 100.0
    assert res["val_metrics"]["tp"] == 3

    comparison = optimizer.compare_strategies()
    by_strategy = {r["strategy_label"]: r for r in comparison}
    assert by_strategy["target_fpr <= 1%"]["target_met"] is False
    assert by_strategy["target_fpr <= 5%"]["target_met"] is False
    assert by_strategy["max_f1"]["target_met"] is None


def test_threshold_optimizer_infeasible_tie_breaks_to_highest_threshold():
    # Lowest achievable FPR is 50%, reached by every threshold in (0.9, 1.0]
    y_val_true = [0, 0, 0, 0, 1, 1]
    y_val_scores = [0.9, 0.9, 1.0, 1.0, 1.0, 0.95]

    res = ThresholdOptimizer(y_val_true, y_val_scores).select_threshold(strategy="target_fpr", target_fpr=1.0)
    assert res["target_met"] is False
    assert res["min_achievable_fpr"] == 50.0
    assert res["selected_threshold"] == 1.0


class MockSaturatedDetector(BaseDetectorAdapter):
    """Mock detector that scores every image exactly 1.0, like saturated chi-square."""
    def __init__(self, name="mock_saturated"):
        super().__init__(name)

    def predict(self, image_path):
        return {
            "score": 1.0,
            "prediction": 1,
            "estimated_payload": 0.0,
            "latency_ms": 1.0,
            "raw": {"status": "ok"}
        }


def test_pipeline_reports_infeasible_target_fpr(mock_dataset, tmp_path):
    manifest_path, root = mock_dataset
    dataset = StegoEvaluationDataset(manifest_path, project_root=root)
    out_dir = tmp_path / "eval_infeasible"

    pipeline = EvaluationPipeline(
        dataset=dataset,
        detectors=[MockSaturatedDetector("sat"), MockFastDetector("ok")],
        output_dir=out_dir,
        val_dataset=dataset,
        threshold_strategy="target_fpr",
        target_fpr=0.0,
    )
    results = pipeline.run()

    sat_info = results["detectors"]["sat"]["threshold_info"]
    assert sat_info["target_met"] is False
    assert sat_info["selected_threshold"] == 1.0
    assert results["detectors"]["ok"]["threshold_info"]["target_met"] is True
    assert results["execution"]["target_fpr"] == 0.0

    frozen = load_threshold_config(out_dir / "frozen_thresholds.json")
    assert frozen["sat"]["target_met"] is False
    assert frozen["ok"]["target_met"] is True

    report = (out_dir / "evaluation_report.md").read_text(encoding="utf-8")
    assert "target FPR <= 0.0%" in report
    assert "| **`sat`** | 1.0000 ⚠ target FPR not met |" in report
    assert "Infeasible validation FPR target" in report
    assert "`sat`: target FPR <= 0.0%, lowest achievable val FPR 100.0%" in report
    assert "`ok`: target FPR" not in report
    assert "`target_fpr <= 1%` ⚠ infeasible" in report


def test_abstention_decision_rule():
    scores = [0.1, 0.48, 0.52, 0.9]
    verdicts, uncertain = apply_decision_rule(scores, threshold=0.5, uncertainty_margin=0.05)
    # 0.48 and 0.52 are in [0.45, 0.55] -> uncertain (-1)
    assert verdicts[0] == 0
    assert verdicts[1] == -1
    assert verdicts[2] == -1
    assert verdicts[3] == 1
    assert list(uncertain) == [False, True, True, False]


def test_abstention_evaluation_metrics():
    y_true = [0, 0, 1, 1]
    y_scores = [0.1, 0.48, 0.52, 0.9]
    res = compute_abstention_evaluation(y_true, y_scores, threshold=0.5, uncertainty_margin=0.05)
    assert res["total_samples"] == 4
    assert res["uncertain_samples"] == 2
    assert res["decisive_samples"] == 2
    assert res["coverage_pct"] == 50.0
    assert res["selective_metrics"]["accuracy"] == 100.0


# --- 9. Probability Calibration Tests ---

def test_brier_score():
    y_true = [0, 0, 1, 1]
    y_perfect = [0.0, 0.0, 1.0, 1.0]
    y_chance = [0.5, 0.5, 0.5, 0.5]

    assert compute_brier_score(y_true, y_perfect) == 0.0
    assert compute_brier_score(y_true, y_chance) == 0.25


def test_expected_calibration_error():
    y_true = [0, 0, 1, 1]
    y_perfect = [0.0, 0.0, 1.0, 1.0]
    ece_res = compute_ece(y_true, y_perfect, n_bins=5)
    assert ece_res["ece"] == 0.0


def test_probability_calibrator_platt():
    y_val_scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    y_val_true = [0, 0, 0, 1, 1, 1]

    cal = ProbabilityCalibrator(method="platt")
    cal.fit(y_val_scores, y_val_true)
    assert cal.is_fitted is True

    probs = cal.predict_proba([0.15, 0.85])
    assert probs[0] < 0.5 < probs[1]
