"""
StegoShield Evaluation Metrics Module

Provides comprehensive, robust metric computation for steganalysis detectors:
- Accuracy, Precision, Recall (TPR), F1-Score
- False Positive Rate (FPR), False Negative Rate (FNR)
- Detection Error Rate (P_E = 0.5 * FPR + 0.5 * FNR)
- ROC-AUC (handled safely when single-class or constant scores occur)
- Confusion Matrix (TP, FP, TN, FN)
- Latency (mean, median, p95, min, max in ms) and Throughput (samples/sec)
- Mean Absolute Error (MAE) for estimated payload vs ground-truth payload rate
"""

import math
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
    precision_recall_curve, average_precision_score
)


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    """
    Compute binary confusion matrix components: TN, FP, FN, TP.
    Guarantees deterministic structure even if a class is absent in y_true/y_pred.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn
    }


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> Optional[float]:
    """
    Compute ROC-AUC safely.
    Returns None if:
    - len(y_true) < 2
    - only one class is present in y_true
    - y_scores is constant or contains NaN/Inf
    """
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)

    if len(y_true) < 2:
        return None

    unique_classes = np.unique(y_true)
    if len(unique_classes) != 2:
        return None

    if not np.all(np.isfinite(y_scores)):
        return None

    if np.all(y_scores == y_scores[0]):
        # Uninformative constant score: ROC is diagonal (0.5)
        return 0.5

    try:
        score = float(roc_auc_score(y_true, y_scores))
        if math.isnan(score) or math.isinf(score):
            return None
        return score
    except ValueError:
        return None


def compute_latency_metrics(latencies_ms: List[float]) -> Dict[str, Optional[float]]:
    """
    Compute latency statistics and throughput from a list of per-sample latencies in milliseconds.
    """
    if not latencies_ms:
        return {
            "mean_ms": None,
            "median_ms": None,
            "p95_ms": None,
            "min_ms": None,
            "max_ms": None,
            "total_ms": 0.0,
            "throughput_fps": None
        }

    arr = np.asarray(latencies_ms, dtype=float)
    total_ms = float(np.sum(arr))
    total_seconds = total_ms / 1000.0 if total_ms > 0 else 0.0
    throughput = (len(arr) / total_seconds) if total_seconds > 0 else None

    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "total_ms": round(total_ms, 3),
        "throughput_fps": round(float(throughput), 2) if throughput is not None else None
    }


def compute_classification_metrics(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    y_scores: Optional[Union[List[float], np.ndarray]] = None,
    latencies_ms: Optional[List[float]] = None,
    payload_true: Optional[Union[List[Optional[float]], np.ndarray]] = None,
    payload_pred: Optional[Union[List[Optional[float]], np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Compute comprehensive steganalysis evaluation metrics.

    Args:
        y_true: Ground-truth binary labels (0 = clean, 1 = stego).
        y_pred: Predicted binary labels (0 = clean, 1 = stego).
        y_scores: Optional continuous scores/probabilities for positive class (stego).
        latencies_ms: Optional per-sample execution times in milliseconds.
        payload_true: Optional ground-truth embedding rate in bpp.
        payload_pred: Optional detector-estimated embedding rate in bpp.

    Returns:
        Structured dictionary of evaluation metrics.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n_samples = len(y_true)

    if n_samples == 0:
        return {
            "sample_count": 0,
            "clean_count": 0,
            "stego_count": 0,
            "majority_baseline_accuracy": None,
            "confusion_matrix": {"tp": 0, "fp": 0, "tn": 0, "fn": 0},
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "false_positive_rate": None,
            "false_negative_rate": None,
            "p_e": None,
            "roc_auc": None,
            "mae_payload": None,
            "latency": compute_latency_metrics([])
        }

    cm = compute_confusion_matrix(y_true, y_pred)
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]

    clean_count = int(np.sum(y_true == 0))
    stego_count = int(np.sum(y_true == 1))

    # Majority baseline accuracy: accuracy by always predicting the dominant class
    majority_count = max(clean_count, stego_count)
    majority_baseline = (majority_count / n_samples) * 100.0 if n_samples > 0 else 0.0

    acc = float(accuracy_score(y_true, y_pred)) * 100.0
    prec = float(precision_score(y_true, y_pred, zero_division=0)) * 100.0
    rec = float(recall_score(y_true, y_pred, zero_division=0)) * 100.0
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # False Positive Rate (FPR) = FP / (FP + TN)
    fpr = (float(fp) / float(fp + tn) * 100.0) if (fp + tn) > 0 else None

    # False Negative Rate (FNR) = FN / (FN + TP)
    fnr = (float(fn) / float(fn + tp) * 100.0) if (fn + tp) > 0 else None

    # P_E: Detection error rate standard in steganalysis
    # P_E = 0.5 * FPR + 0.5 * FNR (between 0.0 and 1.0)
    if fpr is not None and fnr is not None:
        p_e = round(0.5 * (fpr / 100.0) + 0.5 * (fnr / 100.0), 4)
    elif fpr is not None:
        p_e = round(0.5 * (fpr / 100.0), 4)
    elif fnr is not None:
        p_e = round(0.5 * (fnr / 100.0), 4)
    else:
        p_e = None

    # ROC-AUC
    auc = None
    if y_scores is not None and len(y_scores) == n_samples:
        auc = compute_roc_auc(y_true, np.asarray(y_scores, dtype=float))

    # Payload estimation Mean Absolute Error (MAE)
    mae_payload = None
    if payload_true is not None and payload_pred is not None:
        errors = []
        for pt, pp in zip(payload_true, payload_pred):
            if pt is not None and pp is not None:
                try:
                    f_pt = float(pt)
                    f_pp = float(pp)
                    if math.isfinite(f_pt) and math.isfinite(f_pp):
                        errors.append(abs(f_pp - f_pt))
                except (ValueError, TypeError):
                    continue
        if errors:
            mae_payload = round(float(np.mean(errors)), 5)

    latency_metrics = compute_latency_metrics(latencies_ms if latencies_ms is not None else [])

    return {
        "sample_count": n_samples,
        "clean_count": clean_count,
        "stego_count": stego_count,
        "majority_baseline_accuracy": round(majority_baseline, 2),
        "confusion_matrix": cm,
        "accuracy": round(acc, 2),
        "precision": round(prec, 2),
        "recall": round(rec, 2),
        "f1_score": round(f1, 4),
        "false_positive_rate": round(fpr, 2) if fpr is not None else None,
        "false_negative_rate": round(fnr, 2) if fnr is not None else None,
        "p_e": p_e,
        "roc_auc": round(auc, 4) if auc is not None else None,
        "mae_payload": mae_payload,
        "latency": latency_metrics
    }


def compute_roc_curve_data(
    y_true: Union[List[int], np.ndarray],
    y_scores: Union[List[float], np.ndarray],
) -> Dict[str, Any]:
    """
    Compute ROC curve points and AUC.
    Returns None values if fewer than 2 classes are present.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)

    if len(np.unique(y_true)) != 2 or not np.all(np.isfinite(y_scores)):
        return {
            "valid": False,
            "fpr": [],
            "tpr": [],
            "thresholds": [],
            "roc_auc": None
        }

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    auc = compute_roc_auc(y_true, y_scores)

    return {
        "valid": True,
        "fpr": [round(float(x), 4) for x in fpr],
        "tpr": [round(float(x), 4) for x in tpr],
        "thresholds": [round(float(x), 4) for x in thresholds],
        "roc_auc": round(auc, 4) if auc is not None else None
    }


def compute_precision_recall_curve_data(
    y_true: Union[List[int], np.ndarray],
    y_scores: Union[List[float], np.ndarray],
) -> Dict[str, Any]:
    """
    Compute Precision-Recall curve points and Average Precision (AP).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)

    if len(np.unique(y_true)) != 2 or not np.all(np.isfinite(y_scores)):
        return {
            "valid": False,
            "precision": [],
            "recall": [],
            "thresholds": [],
            "average_precision": None
        }

    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    ap = float(average_precision_score(y_true, y_scores))

    return {
        "valid": True,
        "precision": [round(float(x), 4) for x in precision],
        "recall": [round(float(x), 4) for x in recall],
        "thresholds": [round(float(x), 4) for x in thresholds],
        "average_precision": round(ap, 4)
    }


def compute_bootstrap_ci(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
    y_scores: Optional[Union[List[float], np.ndarray]] = None,
    n_bootstraps: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Dict[str, Optional[float]]]:
    """
    Compute non-parametric bootstrap Confidence Intervals (e.g. 95% CI) for core metrics.

    Handles small sample sizes, single-class resamples, and NaN values safely.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n_samples = len(y_true)

    if n_samples < 5:
        return {}

    y_scores = np.asarray(y_scores, dtype=float) if y_scores is not None else None

    rng = np.random.RandomState(seed)
    alpha = (1.0 - ci_level) / 2.0
    lower_pct = alpha * 100.0
    upper_pct = (1.0 - alpha) * 100.0

    boot_metrics: Dict[str, List[float]] = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1_score": [],
        "fpr": [],
        "fnr": [],
        "p_e": [],
        "roc_auc": []
    }

    for _ in range(n_bootstraps):
        idx = rng.randint(0, n_samples, size=n_samples)
        b_true = y_true[idx]
        b_pred = y_pred[idx]
        b_scores = y_scores[idx] if y_scores is not None else None

        cm = compute_confusion_matrix(b_true, b_pred)
        tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]

        acc = (tp + tn) / n_samples * 100.0
        prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec) / 100.0) if (prec + rec) > 0 else 0.0
        fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
        fnr = (fn / (fn + tp) * 100.0) if (fn + tp) > 0 else 0.0
        p_e = 0.5 * (fpr / 100.0) + 0.5 * (fnr / 100.0)

        boot_metrics["accuracy"].append(acc)
        boot_metrics["precision"].append(prec)
        boot_metrics["recall"].append(rec)
        boot_metrics["f1_score"].append(f1)
        boot_metrics["fpr"].append(fpr)
        boot_metrics["fnr"].append(fnr)
        boot_metrics["p_e"].append(p_e)

        if b_scores is not None and len(np.unique(b_true)) == 2:
            auc = compute_roc_auc(b_true, b_scores)
            if auc is not None:
                boot_metrics["roc_auc"].append(auc)

    ci_results: Dict[str, Dict[str, Optional[float]]] = {}
    point_est = compute_classification_metrics(y_true, y_pred, y_scores)

    for k in ["accuracy", "precision", "recall", "f1_score", "p_e"]:
        vals = boot_metrics[k]
        if vals:
            ci_results[k] = {
                "point": point_est.get(k),
                "ci_lower": round(float(np.percentile(vals, lower_pct)), 4),
                "ci_upper": round(float(np.percentile(vals, upper_pct)), 4),
            }

    # FPR
    if boot_metrics["fpr"]:
        ci_results["false_positive_rate"] = {
            "point": point_est.get("false_positive_rate"),
            "ci_lower": round(float(np.percentile(boot_metrics["fpr"], lower_pct)), 4),
            "ci_upper": round(float(np.percentile(boot_metrics["fpr"], upper_pct)), 4),
        }

    # ROC-AUC
    if boot_metrics["roc_auc"] and len(boot_metrics["roc_auc"]) >= (n_bootstraps // 2):
        ci_results["roc_auc"] = {
            "point": point_est.get("roc_auc"),
            "ci_lower": round(float(np.percentile(boot_metrics["roc_auc"], lower_pct)), 4),
            "ci_upper": round(float(np.percentile(boot_metrics["roc_auc"], upper_pct)), 4),
        }

    return ci_results
