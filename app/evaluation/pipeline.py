"""
StegoShield Reproducible Evaluation Pipeline Engine

Executes standardized evaluation of steganalysis detectors (Chi-Square, RS Analysis, SPA, SRNet, Ensemble)
with:
- Deterministic splits and comparable sample guarantees.
- Validation-only threshold selection (max_f1, min_pe, target_fpr, balanced).
- Validation-only probability calibration (Platt scaling, Isotonic regression) with Brier and ECE scores.
- Uncertainty / Abstention margin handling (UNCERTAIN verdicts).
- Bootstrap Confidence Intervals (95% CI) for core metrics.
- ROC and Precision-Recall curve point generation.
- Stratified reporting by format, variant, payload rate, image size, algorithm, and source.
- Export of machine-readable JSON/CSV and comprehensive Markdown reports.
"""

import os
import sys
import json
import time
import platform
from pathlib import Path
from datetime import datetime, timezone
from typing import Dict, List, Optional, Union, Any, Sequence
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

from app.evaluation.metrics import (
    compute_classification_metrics,
    compute_roc_curve_data,
    compute_precision_recall_curve_data,
    compute_bootstrap_ci
)
from app.evaluation.dataset import StegoEvaluationDataset, resolve_image_path
from app.evaluation.exclusions import ALL as SUBSET_ALL, SplitExclusions
from app.evaluation.detectors import (
    BaseDetectorAdapter,
    get_detector,
    AVAILABLE_DETECTORS,
    DetectorError,
    DetectorModelError
)
from app.evaluation.thresholding import (
    ThresholdOptimizer,
    apply_decision_rule,
    compute_abstention_evaluation,
    save_threshold_config
)
from app.evaluation.calibration import (
    ProbabilityCalibrator,
    compute_brier_score,
    compute_ece,
    PROBABILITY_INTERPRETATION_ASSESSMENT
)


class EvaluationPipeline:
    """
    Comprehensive multi-detector evaluation and calibration pipeline.
    """

    def __init__(
        self,
        dataset: StegoEvaluationDataset,
        detectors: Sequence[Union[str, BaseDetectorAdapter]],
        output_dir: Union[str, Path] = "reports/evaluation",
        detector_kwargs: Optional[Dict[str, Dict[str, Any]]] = None,
        val_dataset: Optional[StegoEvaluationDataset] = None,
        threshold_strategy: str = "default",
        target_fpr: float = 5.0,
        uncertainty_margin: float = 0.05,
        calibrate: bool = False,
        calibration_method: str = "platt",
        compute_ci: bool = False,
        ci_bootstraps: int = 1000,
        seed: int = 42,
        exclusions: Optional[SplitExclusions] = None,
    ):
        self.dataset = dataset
        # Split-hygiene subsets (app/evaluation/exclusions.py) are reported next to the
        # overall metrics of the primary dataset; validation threshold fitting is unchanged.
        self.exclusions = exclusions
        self.val_dataset = val_dataset
        self.output_dir = Path(output_dir)
        if not self.output_dir.is_absolute():
            self.output_dir = (PROJECT_ROOT / self.output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.threshold_strategy = threshold_strategy
        self.target_fpr = target_fpr
        self.uncertainty_margin = uncertainty_margin
        self.calibrate = calibrate
        self.calibration_method = calibration_method
        self.compute_ci = compute_ci
        self.ci_bootstraps = ci_bootstraps
        self.seed = seed

        self.detector_kwargs = detector_kwargs or {}
        self.detectors: Dict[str, BaseDetectorAdapter] = {}

        for d in detectors:
            if isinstance(d, BaseDetectorAdapter):
                self.detectors[d.name] = d
            elif isinstance(d, str):
                kwargs = self.detector_kwargs.get(d, {})
                self.detectors[d] = get_detector(d, **kwargs)
            else:
                raise TypeError(f"Invalid detector type: {type(d)}")

        if not self.detectors:
            raise ValueError("No detectors specified for evaluation.")

    def run(self, progress_callback: Optional[Any] = None) -> Dict[str, Any]:
        """
        Execute full evaluation workflow:
        1. (Optional) Run validation set for threshold optimization and calibration.
        2. Evaluate held-out test dataset using frozen configuration.
        3. Compute overall, stratified, curve, calibration, and CI metrics.
        4. Export all artifacts.
        """
        start_time_utc = datetime.now(timezone.utc).isoformat()
        t_start = time.perf_counter()

        detector_names = list(self.detectors.keys())
        frozen_thresholds: Dict[str, Dict[str, Any]] = {}
        calibrators: Dict[str, ProbabilityCalibrator] = {}
        val_threshold_comparisons: Dict[str, Any] = {}

        # -------------------------------------------------------------------------
        # Phase 1: Validation Set Threshold Selection & Calibration (If Provided)
        # -------------------------------------------------------------------------
        if self.val_dataset is not None:
            print(f"Phase 1: Optimizing thresholds and calibration on VALIDATION data ({len(self.val_dataset)} samples)...")
            val_results = self._evaluate_split(self.val_dataset, desc="Validation")

            for name in detector_names:
                v_true = val_results["common_y_true"]
                v_scores = val_results["det_data"][name]["y_scores"]

                # Threshold selection & strategy comparison
                optimizer = ThresholdOptimizer(v_true, v_scores)
                thresh_info = optimizer.select_threshold(
                    strategy=self.threshold_strategy,
                    target_fpr=self.target_fpr
                )
                frozen_thresholds[name] = thresh_info
                if thresh_info.get("target_met") is False:
                    print(f"Warning: {name}: {thresh_info['note']}")
                val_threshold_comparisons[name] = optimizer.compare_strategies()

                # Calibration fitting
                if self.calibrate and len(np.unique(v_true)) == 2:
                    try:
                        cal = ProbabilityCalibrator(method=self.calibration_method)
                        cal.fit(v_scores, v_true)
                        calibrators[name] = cal
                    except Exception as e:
                        print(f"Warning: Calibration fit failed for {name}: {e}")

            # Save frozen thresholds, strategy comparison, and calibrator parameters
            save_threshold_config(frozen_thresholds, self.output_dir / "frozen_thresholds.json")
            with open(self.output_dir / "threshold_strategy_comparison.json", "w", encoding="utf-8") as f:
                json.dump(val_threshold_comparisons, f, indent=2)
            if calibrators:
                cal_params = {k: v.params for k, v in calibrators.items()}
                with open(self.output_dir / "calibration_params.json", "w", encoding="utf-8") as f:
                    json.dump(cal_params, f, indent=2)

        # -------------------------------------------------------------------------
        # Phase 2: Evaluation on Primary/Test Dataset
        # -------------------------------------------------------------------------
        print(f"Phase 2: Evaluating primary dataset ({len(self.dataset)} samples) across {detector_names}...")
        test_eval = self._evaluate_split(
            self.dataset,
            desc="Evaluation",
            frozen_thresholds=frozen_thresholds,
            calibrators=calibrators,
            progress_callback=progress_callback
        )

        pred_df = pd.DataFrame(test_eval["prediction_rows"])
        common_y_true = test_eval["common_y_true"]
        common_payload_true = test_eval["common_payload_true"]

        total_duration_sec = round(time.perf_counter() - t_start, 2)
        end_time_utc = datetime.now(timezone.utc).isoformat()

        # -------------------------------------------------------------------------
        # Phase 3: Metrics, Stratified Slices, Curves, Calibration & CIs
        # -------------------------------------------------------------------------
        results_by_detector: Dict[str, Any] = {}
        all_curves: Dict[str, Any] = {}

        for name in detector_names:
            d_info = test_eval["det_data"][name]
            y_pred = d_info["y_pred"]
            y_scores = d_info["y_scores"]
            latencies = d_info["latencies_ms"]
            p_preds = d_info["payload_pred"]

            # Overall metrics
            overall = compute_classification_metrics(
                y_true=common_y_true,
                y_pred=y_pred,
                y_scores=y_scores,
                latencies_ms=latencies,
                payload_true=common_payload_true,
                payload_pred=p_preds
            )

            # Curves
            roc_data = compute_roc_curve_data(common_y_true, y_scores)
            pr_data = compute_precision_recall_curve_data(common_y_true, y_scores)
            all_curves[name] = {"roc": roc_data, "pr": pr_data}

            # Calibration metrics (Brier, ECE)
            cal_metrics = {
                "brier_score_raw": compute_brier_score(common_y_true, y_scores),
                "ece_raw": compute_ece(common_y_true, y_scores)
            }
            if name in calibrators:
                y_cal_scores = calibrators[name].predict_proba(y_scores)
                cal_metrics["brier_score_calibrated"] = compute_brier_score(common_y_true, y_cal_scores)
                cal_metrics["ece_calibrated"] = compute_ece(common_y_true, y_cal_scores)

            # Abstention / Uncertainty evaluation
            applied_thresh = frozen_thresholds.get(name, {}).get("selected_threshold", 0.5)
            abstention_metrics = compute_abstention_evaluation(
                y_true=common_y_true,
                y_scores=y_scores,
                threshold=applied_thresh,
                uncertainty_margin=self.uncertainty_margin
            )

            # Bootstrap Confidence Intervals (95% CI)
            bootstrap_cis = {}
            if self.compute_ci and len(common_y_true) >= 10:
                bootstrap_cis = compute_bootstrap_ci(
                    y_true=common_y_true,
                    y_pred=y_pred,
                    y_scores=y_scores,
                    n_bootstraps=self.ci_bootstraps,
                    ci_level=0.95,
                    seed=self.seed
                )

            # Slices across required categories
            by_format = self._compute_slices(pred_df, name, group_col="format")
            by_variant = self._compute_slices(pred_df, name, group_col="variant")
            by_algorithm = self._compute_slices(pred_df, name, group_col="algorithm", clean_baseline=True)
            by_payload_rate = self._compute_slices(pred_df, name, group_col="payload_bin")
            by_image_size = self._compute_slices(pred_df, name, group_col="image_size")
            by_image_source = self._compute_slices(pred_df, name, group_col="image_source")
            hygiene_subsets = self._compute_hygiene_subsets(pred_df, name)

            results_by_detector[name] = {
                "overall": overall,
                "confidence_intervals_95": bootstrap_cis,
                "calibration": cal_metrics,
                "abstention": abstention_metrics,
                "curves": {"roc_auc": roc_data["roc_auc"], "average_precision": pr_data["average_precision"]},
                "applied_threshold": applied_thresh,
                "threshold_info": frozen_thresholds.get(name),
                "by_format": by_format,
                "by_variant": by_variant,
                "by_algorithm": by_algorithm,
                "by_payload_rate": by_payload_rate,
                "by_image_size": by_image_size,
                "by_image_source": by_image_source,
                "hygiene_subsets": hygiene_subsets
            }

        # -------------------------------------------------------------------------
        # Phase 4: Artifact Generation
        # -------------------------------------------------------------------------
        pred_csv_path = self.output_dir / "predictions.csv"
        pred_df.to_csv(pred_csv_path, index=False)

        curves_json_path = self.output_dir / "curves.json"
        with open(curves_json_path, "w", encoding="utf-8") as f:
            json.dump(all_curves, f, indent=2)

        execution_metadata = {
            "start_time_utc": start_time_utc,
            "end_time_utc": end_time_utc,
            "duration_seconds": total_duration_sec,
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "dataset_info": self.dataset.get_summary(),
            "val_dataset_info": self.val_dataset.get_summary() if self.val_dataset else None,
            "evaluated_detectors": detector_names,
            "threshold_strategy": self.threshold_strategy,
            "target_fpr": self.target_fpr if self.threshold_strategy == "target_fpr" else None,
            "uncertainty_margin": self.uncertainty_margin,
            "calibrated": self.calibrate,
            "calibration_method": self.calibration_method if self.calibrate else None,
            "ci_bootstrapped": self.compute_ci,
            "seed": self.seed,
            "exclusions": self.exclusions.describe() if self.exclusions is not None else None
        }

        full_results = {
            "execution": execution_metadata,
            "dataset": self.dataset.get_summary(),
            "val_threshold_comparisons": val_threshold_comparisons,
            "detectors": results_by_detector
        }

        results_json_path = self.output_dir / "evaluation_results.json"
        with open(results_json_path, "w", encoding="utf-8") as f:
            json.dump(full_results, f, indent=2)

        report_md_path = self.output_dir / "evaluation_report.md"
        report_text = self._render_markdown_report(full_results)
        with open(report_md_path, "w", encoding="utf-8") as f:
            f.write(report_text)

        print(f"\nEvaluation complete in {total_duration_sec}s.")
        print(f"Results saved to: {results_json_path}")
        print(f"Predictions saved to: {pred_csv_path}")
        print(f"Curve points: {curves_json_path}")
        print(f"Markdown report: {report_md_path}")

        return full_results

    def _evaluate_split(
        self,
        dataset: StegoEvaluationDataset,
        desc: str = "Evaluation",
        frozen_thresholds: Optional[Dict[str, Dict[str, Any]]] = None,
        calibrators: Optional[Dict[str, ProbabilityCalibrator]] = None,
        progress_callback: Optional[Any] = None
    ) -> Dict[str, Any]:
        """Evaluate all detectors over a dataset split."""
        n_samples = len(dataset)
        detector_names = list(self.detectors.keys())

        prediction_rows: List[Dict[str, Any]] = []
        det_data: Dict[str, Dict[str, List[Any]]] = {
            name: {"y_pred": [], "y_scores": [], "latencies_ms": [], "payload_pred": []}
            for name in detector_names
        }
        common_y_true: List[int] = []
        common_payload_true: List[Optional[float]] = []

        frozen_thresholds = frozen_thresholds or {}
        calibrators = calibrators or {}

        for idx, item in enumerate(dataset):
            img_path = item["image_path"]
            label = item["label"]
            payload_bpp = item["payload_bpp"]

            common_y_true.append(label)
            common_payload_true.append(payload_bpp)

            row: Dict[str, Any] = {
                "sample_idx": idx,
                "rel_path": item["rel_path"],
                "cover_id": item["cover_id"],
                "label": label,
                "algorithm": item["algorithm"],
                "variant": item["variant"],
                "format": item["format"],
                "image_size": item.get("image_size", "512x512"),
                "image_source": item.get("image_source", "archive(1)"),
                "payload_bpp": payload_bpp,
                "payload_bin": item["payload_bin"]
            }
            if self.exclusions is not None:
                row["hygiene"] = self.exclusions.tag(item["rel_path"], item["cover_id"])

            for name, adapter in self.detectors.items():
                try:
                    res = adapter.predict(img_path)
                    score = float(res["score"])
                    lat = float(res["latency_ms"])
                    est_p = res["estimated_payload"]

                    # Apply frozen validation threshold if present
                    if name in frozen_thresholds:
                        thresh = frozen_thresholds[name]["selected_threshold"]
                        pred = 1 if score >= thresh else 0
                    else:
                        pred = res["prediction"]

                    # Optional uncertainty flag
                    applied_thresh = frozen_thresholds.get(name, {}).get("selected_threshold", 0.5)
                    verdict_arr, uncertain_arr = apply_decision_rule(
                        [score], threshold=applied_thresh, uncertainty_margin=self.uncertainty_margin
                    )
                    is_uncertain = bool(uncertain_arr[0])

                    det_data[name]["y_pred"].append(pred)
                    det_data[name]["y_scores"].append(score)
                    det_data[name]["latencies_ms"].append(lat)
                    det_data[name]["payload_pred"].append(est_p)

                    row[f"{name}_pred"] = pred
                    row[f"{name}_score"] = score
                    row[f"{name}_uncertain"] = is_uncertain
                    row[f"{name}_latency_ms"] = lat
                    row[f"{name}_est_payload"] = est_p

                    if name in calibrators:
                        cal_prob = float(calibrators[name].predict_proba([score])[0])
                        row[f"{name}_calibrated_prob"] = round(cal_prob, 4)

                except Exception as e:
                    det_data[name]["y_pred"].append(0)
                    det_data[name]["y_scores"].append(0.0)
                    det_data[name]["latencies_ms"].append(0.0)
                    det_data[name]["payload_pred"].append(None)

                    row[f"{name}_pred"] = None
                    row[f"{name}_score"] = None
                    row[f"{name}_error"] = str(e)

            prediction_rows.append(row)

            if progress_callback:
                progress_callback(idx + 1, n_samples)
            elif (idx + 1) % 100 == 0 or (idx + 1) == n_samples:
                print(f"  [{desc}] Processed {idx + 1}/{n_samples} images", flush=True)

        return {
            "prediction_rows": prediction_rows,
            "det_data": det_data,
            "common_y_true": common_y_true,
            "common_payload_true": common_payload_true
        }

    def _compute_slices(
        self,
        pred_df: pd.DataFrame,
        detector_name: str,
        group_col: str,
        clean_baseline: bool = False
    ) -> Dict[str, Dict[str, Any]]:
        """Compute metrics for slices of data defined by group_col."""
        slice_results: Dict[str, Dict[str, Any]] = {}
        pred_col = f"{detector_name}_pred"
        score_col = f"{detector_name}_score"
        lat_col = f"{detector_name}_latency_ms"
        est_p_col = f"{detector_name}_est_payload"

        clean_mask = pred_df["label"] == 0

        for val, sub in pred_df.groupby(group_col):
            val_str = str(val)

            if clean_baseline and val_str != "clean":
                stego_group_mask = (pred_df[group_col] == val) & (pred_df["label"] == 1)
                df_to_score = pred_df[clean_mask | stego_group_mask]
            else:
                df_to_score = sub

            if len(df_to_score) == 0:
                continue

            y_t = df_to_score["label"].to_numpy()
            y_p = df_to_score[pred_col].to_numpy()
            y_s = df_to_score[score_col].to_numpy()
            lats = df_to_score[lat_col].dropna().tolist()
            p_t = df_to_score["payload_bpp"].to_numpy()
            p_p = df_to_score[est_p_col].to_numpy()

            metrics = compute_classification_metrics(
                y_true=y_t,
                y_pred=y_p,
                y_scores=y_s,
                latencies_ms=lats,
                payload_true=p_t,
                payload_pred=p_p
            )
            slice_results[val_str] = metrics

        return slice_results

    def _compute_hygiene_subsets(self, pred_df: pd.DataFrame, detector_name: str) -> Dict[str, Dict[str, Any]]:
        """Metrics on each split-hygiene subset except 'all' (that is the overall block)."""
        if self.exclusions is None or pred_df.empty:
            return {}
        masks = self.exclusions.masks(pred_df["rel_path"].tolist(), pred_df["label"].tolist(),
                                      pred_df["cover_id"].tolist())
        out: Dict[str, Dict[str, Any]] = {}
        for subset, mask in masks.items():
            if subset == SUBSET_ALL:
                continue
            sub = pred_df[mask]
            if sub.empty:
                out[subset] = {"sample_count": 0}
                continue
            out[subset] = compute_classification_metrics(
                y_true=sub["label"].to_numpy(),
                y_pred=sub[f"{detector_name}_pred"].to_numpy(),
                y_scores=sub[f"{detector_name}_score"].to_numpy(),
                latencies_ms=sub[f"{detector_name}_latency_ms"].dropna().tolist(),
                payload_true=sub["payload_bpp"].to_numpy(),
                payload_pred=sub[f"{detector_name}_est_payload"].to_numpy(),
            )
        return out

    def _render_markdown_report(self, results: Dict[str, Any]) -> str:
        """Render comprehensive GitHub-flavored Markdown report."""
        exec_info = results["execution"]
        ds_info = results["dataset"]
        dets = results["detectors"]

        lines = [
            "# StegoShield Evaluation Benchmark Report",
            "",
            f"**Execution Timestamp**: {exec_info['start_time_utc']}  ",
            f"**Environment**: Python {exec_info['python_version']} on {exec_info['platform']}  ",
            f"**Total Duration**: {exec_info['duration_seconds']} seconds  ",
            f"**Manifest Evaluated**: `{ds_info['manifest_file']}`  ",
            f"**Total Evaluated Samples**: {ds_info['evaluated_samples']} "
            f"({ds_info['clean_count']} clean, {ds_info['stego_count']} stego)  ",
            f"**Majority Class Baseline**: {ds_info['majority_baseline_accuracy']}%  ",
            f"**Threshold Selection Strategy**: `{exec_info['threshold_strategy']}` (selected on validation data)"
            + (f", target FPR <= {exec_info['target_fpr']}%" if exec_info.get("target_fpr") is not None else "")
            + "  ",
            f"**Uncertainty Margin**: ±{exec_info['uncertainty_margin']}  ",
            f"**Probability Calibration**: `{exec_info['calibrated']}` (method: `{exec_info['calibration_method']}`)  ",
            "",
            "---",
            "",
            "## 1. Overall Detector Comparison",
            "",
            "All detectors below were evaluated on the **exact same set of samples** under identical conditions.",
            "",
            "| Detector | Threshold | Accuracy (%) | Precision (%) | Recall / TPR (%) | FPR (%) | F1 Score | P_E | ROC-AUC | Brier Score | ECE | Mean Latency (ms) | Throughput (fps) |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]

        for d_name, d_res in dets.items():
            ov = d_res["overall"]
            lat = ov["latency"]
            cal = d_res.get("calibration", {})
            thresh = d_res.get("applied_threshold", 0.5)
            infeasible = (d_res.get("threshold_info") or {}).get("target_met") is False
            thresh_cell = f"{thresh:.4f} ⚠ target FPR not met" if infeasible else f"{thresh:.4f}"

            lines.append(
                f"| **`{d_name}`** | {thresh_cell} | {ov['accuracy']}% | "
                f"{ov['precision']}% | {ov['recall']}% | "
                f"{ov['false_positive_rate'] if ov['false_positive_rate'] is not None else 'N/A'}% | "
                f"{ov['f1_score']:.4f} | {ov['p_e'] if ov['p_e'] is not None else 'N/A'} | "
                f"{ov['roc_auc'] if ov['roc_auc'] is not None else 'N/A'} | "
                f"{cal.get('brier_score_raw', 'N/A')} | "
                f"{cal.get('ece_raw', {}).get('ece', 'N/A')} | "
                f"{lat['mean_ms'] if lat['mean_ms'] is not None else 'N/A'} | "
                f"{lat['throughput_fps'] if lat['throughput_fps'] is not None else 'N/A'} |"
            )

        infeasible_dets = {
            d_name: d_res["threshold_info"] for d_name, d_res in dets.items()
            if (d_res.get("threshold_info") or {}).get("target_met") is False
        }
        if infeasible_dets:
            lines += ["", "> **⚠ Infeasible validation FPR target**: no candidate threshold met the target on validation data "
                          "for the detectors below. Their applied threshold is the most conservative lowest-FPR fallback, "
                          "not an operating point that satisfies the target; treat their test metrics accordingly.  "]
            for d_name, info in infeasible_dets.items():
                lines.append(
                    f"> - `{d_name}`: target FPR <= {info.get('target_fpr')}%, lowest achievable val FPR "
                    f"{info.get('min_achievable_fpr')}% at threshold {info.get('selected_threshold')}  "
                )

        lines += [
            "",
            "> **Note on P_E**: $P_E = 0.5 \\times \\text{FPR} + 0.5 \\times \\text{FNR}$. Lower is better (0.0 is perfect detection, 0.5 is chance).",
            "> **Note on Brier Score**: Lower is better (0.0 is perfect probability calibration, 0.25 is chance guessing).",
            "",
        ]

        exc = exec_info.get("exclusions")
        if exc and any(d_res.get("hygiene_subsets") for d_res in dets.values()):
            lines += [
                f"### Split-hygiene subsets (`{exc['file']}`: {exc['leaked_test_covers']} leaked test covers, "
                f"{exc['two_plane_stego']} two-plane stego images)",
                "",
                "The table above covers every image. Rows below repeat the metrics without images on "
                "leaked test covers (`deleaked`, the headline figure), additionally without stego "
                "images that change bit 1 (`deleaked_bit0_scope`), and for the two-plane stego images "
                "alone (`two_plane_stego`, recall only).",
                "",
                "| Detector | Subset | Samples (clean / stego) | Accuracy (%) | Recall / TPR (%) | FPR (%) | P_E | ROC-AUC |",
                "|---|---|---|---|---|---|---|---|",
            ]
            for d_name, d_res in dets.items():
                for subset, m in d_res.get("hygiene_subsets", {}).items():
                    if not m.get("sample_count"):
                        lines.append(f"| `{d_name}` | {subset} | 0 | — | — | — | — | — |")
                        continue
                    na = lambda v: "N/A" if v is None else v  # noqa: E731
                    lines.append(
                        f"| `{d_name}` | {subset} | {m['clean_count']} / {m['stego_count']} | {m['accuracy']} | "
                        f"{m['recall']} | {na(m['false_positive_rate'])} | {na(m['p_e'])} | {na(m['roc_auc'])} |")
            lines.append("")

        # Validation Threshold Strategy Comparison (if val set was provided)
        val_comps = results.get("val_threshold_comparisons")
        if val_comps:
            lines += [
                "",
                "---",
                "",
                "## 2. Validation Threshold Strategies Comparison (Validation Set Only)",
                "",
                "Candidate decision thresholds were compared strictly on validation data to freeze the optimal operating point without test set contamination.",
                "",
                "| Detector | Strategy | Threshold | Accuracy (%) | Precision (%) | Recall (%) | F1 Score | FPR (%) | FNR (%) | P_E |",
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for d_name, strat_list in val_comps.items():
                for s in strat_list:
                    label_cell = f"`{s['strategy_label']}`"
                    if s.get("target_met") is False:
                        label_cell += " ⚠ infeasible"
                    lines.append(
                        f"| **`{d_name}`** | {label_cell} | {s['threshold']:.4f} | "
                        f"{s['accuracy']}% | {s['precision']}% | {s['recall']}% | "
                        f"{s['f1_score']:.4f} | "
                        f"{s['fpr'] if s['fpr'] is not None else 'N/A'}% | "
                        f"{s['fnr'] if s['fnr'] is not None else 'N/A'}% | "
                        f"{s['p_e'] if s['p_e'] is not None else 'N/A'} |"
                    )

        lines += [
            "",
            "---",
            "",
            "## 3. Confusion Matrices & Abstention (Uncertainty)",
            "",
            "| Detector | TP | FP | TN | FN | Decisive Samples | Uncertain Samples | Coverage (%) | Selective Accuracy (%) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]

        for d_name, d_res in dets.items():
            cm = d_res["overall"]["confusion_matrix"]
            ab = d_res.get("abstention", {})
            sel = ab.get("selective_metrics", {})
            lines.append(
                f"| **`{d_name}`** | {cm['tp']} | {cm['fp']} | {cm['tn']} | {cm['fn']} | "
                f"{ab.get('decisive_samples', 'N/A')} | {ab.get('uncertain_samples', 'N/A')} | "
                f"{ab.get('coverage_pct', 'N/A')}% | {sel.get('accuracy', 'N/A')}% |"
            )

        # 95% Confidence Intervals table (if computed)
        any_cis = any(d_res.get("confidence_intervals_95") for d_res in dets.values())
        if any_cis:
            lines += [
                "",
                "---",
                "",
                "## 4. Bootstrap 95% Confidence Intervals",
                "",
                "| Detector | Metric | Point Estimate | 95% CI Lower | 95% CI Upper |",
                "|---|---|---|---|---|",
            ]
            for d_name, d_res in dets.items():
                cis = d_res.get("confidence_intervals_95", {})
                for m_name, m_ci in cis.items():
                    lines.append(
                        f"| **`{d_name}`** | `{m_name}` | {m_ci['point']} | {m_ci['ci_lower']} | {m_ci['ci_upper']} |"
                    )

        lines += [
            "",
            "---",
            "",
            "## 5. Stratified Breakdown by Payload Family / Algorithm",
            "",
            "Each stego family is paired with the common clean baseline so Accuracy, FPR, and ROC-AUC are defined.",
            "",
        ]

        for d_name, d_res in dets.items():
            lines += [
                f"### `{d_name}` by Algorithm",
                "",
                "| Payload Family | Samples | Accuracy (%) | Recall / TPR (%) | FPR (%) | F1 Score | ROC-AUC |",
                "|---|---|---|---|---|---|---|",
            ]
            for algo, m in d_res["by_algorithm"].items():
                lines.append(
                    f"| **{algo}** | {m['sample_count']} | {m['accuracy']}% | {m['recall']}% | "
                    f"{m['false_positive_rate'] if m['false_positive_rate'] is not None else 'N/A'}% | "
                    f"{m['f1_score']:.4f} | {m['roc_auc'] if m['roc_auc'] is not None else 'N/A'} |"
                )
            lines.append("")

        lines += [
            "---",
            "",
            "## 5. Stratified Breakdown by Embedding Variant",
            "",
        ]

        for d_name, d_res in dets.items():
            lines += [
                f"### `{d_name}` by Variant",
                "",
                "| Variant | Samples | Accuracy (%) | Recall / TPR (%) | FPR (%) | F1 Score |",
                "|---|---|---|---|---|---|",
            ]
            for var, m in d_res["by_variant"].items():
                lines.append(
                    f"| **{var}** | {m['sample_count']} | {m['accuracy']}% | {m['recall']}% | "
                    f"{m['false_positive_rate'] if m['false_positive_rate'] is not None else 'N/A'}% | "
                    f"{m['f1_score']:.4f} |"
                )
            lines.append("")

        lines += [
            "---",
            "",
            "## 6. Stratified Breakdown by Payload Rate Bin",
            "",
        ]

        for d_name, d_res in dets.items():
            lines += [
                f"### `{d_name}` by Payload Rate",
                "",
                "| Rate Bin | Samples | Accuracy (%) | Recall / TPR (%) | FPR (%) | F1 Score |",
                "|---|---|---|---|---|---|",
            ]
            for r_bin, m in d_res["by_payload_rate"].items():
                lines.append(
                    f"| **{r_bin}** | {m['sample_count']} | {m['accuracy']}% | {m['recall']}% | "
                    f"{m['false_positive_rate'] if m['false_positive_rate'] is not None else 'N/A'}% | "
                    f"{m['f1_score']:.4f} |"
                )
            lines.append("")

        lines += [
            "---",
            "",
            "## 7. Probability Interpretation & Calibration Assessment",
            "",
            PROBABILITY_INTERPRETATION_ASSESSMENT,
            ""
        ]

        return "\n".join(lines) + "\n"
