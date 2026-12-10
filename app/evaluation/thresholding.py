"""
StegoShield Decision Threshold Selection & Abstention (Uncertainty) Module

Selects decision thresholds strictly on VALIDATION data to prevent test set contamination.
Freezes thresholds into machine-readable configs that can be applied to held-out test data.
Includes abstention / uncertainty band handling for low-confidence verdicts.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np

from app.evaluation.metrics import (
    compute_confusion_matrix,
    compute_classification_metrics
)


class ThresholdOptimizer:
    """
    Selects, compares, and evaluates decision thresholds strictly on validation data.
    """

    def __init__(
        self,
        y_val_true: Union[List[int], np.ndarray],
        y_val_scores: Union[List[float], np.ndarray],
        threshold_steps: int = 201,
    ):
        self.y_val_true = np.asarray(y_val_true, dtype=int)
        self.y_val_scores = np.asarray(y_val_scores, dtype=float)
        self.threshold_steps = threshold_steps

        if len(self.y_val_true) != len(self.y_val_scores):
            raise ValueError("y_val_true and y_val_scores must have the same length.")

    def sweep_thresholds(self) -> List[Dict[str, Any]]:
        """
        Evaluate candidate thresholds across [0.0, 1.0] and compute metrics for each.
        """
        thresholds = np.linspace(0.0, 1.0, self.threshold_steps)
        sweep_results = []

        for thresh in thresholds:
            t = float(thresh)
            y_pred = (self.y_val_scores >= t).astype(int)
            metrics = compute_classification_metrics(
                y_true=self.y_val_true,
                y_pred=y_pred,
                y_scores=self.y_val_scores
            )
            sweep_results.append({
                "threshold": round(t, 4),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "fpr": metrics["false_positive_rate"],
                "fnr": metrics["false_negative_rate"],
                "p_e": metrics["p_e"],
                "tp": metrics["confusion_matrix"]["tp"],
                "fp": metrics["confusion_matrix"]["fp"],
                "tn": metrics["confusion_matrix"]["tn"],
                "fn": metrics["confusion_matrix"]["fn"],
            })

        return sweep_results

    def select_threshold(
        self,
        strategy: str = "max_f1",
        target_fpr: float = 5.0,
    ) -> Dict[str, Any]:
        """
        Select the optimal decision threshold based on a chosen validation strategy.

        Strategies:
            - 'max_f1': Maximizes F1 score on validation set.
            - 'min_pe': Minimizes detection error rate P_E on validation set.
            - 'target_fpr': Maximizes recall subject to FPR <= target_fpr (in %).
            - 'balanced': Minimizes absolute difference between precision and recall.
            - 'default': Fixed standard threshold 0.5.
        """
        sweep = self.sweep_thresholds()
        if not sweep:
            raise ValueError("No candidate thresholds to evaluate.")

        selected = None
        target_met: Optional[bool] = None
        min_achievable_fpr: Optional[float] = None
        strategy_clean = strategy.lower().strip()

        if strategy_clean == "default":
            # Closest threshold to 0.5
            selected = min(sweep, key=lambda x: abs(x["threshold"] - 0.5))

        elif strategy_clean == "max_f1":
            # Highest F1, breaking ties by lowest P_E
            selected = max(sweep, key=lambda x: (x["f1_score"] if x["f1_score"] is not None else -1.0,
                                                 -(x["p_e"] if x["p_e"] is not None else 1.0)))

        elif strategy_clean == "min_pe":
            # Lowest P_E, breaking ties by highest F1
            valid_pe = [x for x in sweep if x["p_e"] is not None]
            if valid_pe:
                selected = min(valid_pe, key=lambda x: (x["p_e"], -(x["f1_score"] or 0.0)))
            else:
                selected = sweep[len(sweep) // 2]

        elif strategy_clean == "target_fpr":
            # Subsets with FPR <= target_fpr
            feasible = [x for x in sweep if x["fpr"] is not None and x["fpr"] <= target_fpr]
            if feasible:
                # Maximize recall
                target_met = True
                selected = max(feasible, key=lambda x: (x["recall"] if x["recall"] is not None else -1.0,
                                                        x["f1_score"] or 0.0))
            else:
                # Target is infeasible: fall back to the lowest FPR available, breaking ties
                # toward the most conservative (highest) threshold, i.e. the fewest positives.
                # A saturated detector (every clean score at 1.0) otherwise lands on 0.0.
                target_met = False
                selected = min(sweep, key=lambda x: (x["fpr"] if x["fpr"] is not None else 100.0,
                                                     -x["threshold"]))
                min_achievable_fpr = selected["fpr"]

        elif strategy_clean == "balanced":
            # Minimize |precision - recall| among candidates with recall > 0
            with_rec = [x for x in sweep if (x["recall"] or 0.0) > 0 and (x["precision"] or 0.0) > 0]
            if with_rec:
                selected = min(with_rec, key=lambda x: abs(x["precision"] - x["recall"]))
            else:
                selected = max(sweep, key=lambda x: x["accuracy"] or 0.0)

        else:
            raise ValueError(f"Unknown threshold strategy: '{strategy}'. "
                             "Available: 'max_f1', 'min_pe', 'target_fpr', 'balanced', 'default'")

        result = {
            "strategy": strategy_clean,
            "target_fpr": target_fpr if strategy_clean == "target_fpr" else None,
            "target_met": target_met,
            "selected_threshold": selected["threshold"],
            "val_metrics": selected
        }
        if target_met is False:
            result["min_achievable_fpr"] = min_achievable_fpr
            result["note"] = (f"INFEASIBLE: no threshold reaches FPR <= {target_fpr}% on validation data "
                              f"(lowest achievable FPR {min_achievable_fpr}%); using the most conservative "
                              f"lowest-FPR threshold instead.")
        return result

    def compare_strategies(self) -> List[Dict[str, Any]]:
        """
        Compare all threshold selection strategies on validation data.
        Returns comparative table rows.
        """
        strategies = [
            ("default (0.50)", "default", 5.0),
            ("target_fpr <= 1%", "target_fpr", 1.0),
            ("target_fpr <= 5%", "target_fpr", 5.0),
            ("min_pe", "min_pe", 5.0),
            ("max_f1", "max_f1", 5.0),
            ("balanced (prec ~ rec)", "balanced", 5.0),
        ]
        comparison = []
        for label, strat, fpr in strategies:
            res = self.select_threshold(strategy=strat, target_fpr=fpr)
            vm = res["val_metrics"]
            comparison.append({
                "strategy_label": label,
                "strategy": strat,
                "target_met": res["target_met"],
                "threshold": res["selected_threshold"],
                "accuracy": vm["accuracy"],
                "precision": vm["precision"],
                "recall": vm["recall"],
                "f1_score": vm["f1_score"],
                "fpr": vm["fpr"],
                "fnr": vm["fnr"],
                "p_e": vm["p_e"],
            })
        return comparison


def apply_decision_rule(
    scores: Union[List[float], np.ndarray],
    threshold: float,
    uncertainty_margin: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply decision threshold with optional uncertainty/abstention margin.

    Args:
        scores: Continuous prediction scores in [0.0, 1.0].
        threshold: Decision threshold.
        uncertainty_margin: If > 0, scores in [threshold - margin, threshold + margin]
                            are flagged as UNCERTAIN (-1).

    Returns:
        (verdicts, is_uncertain):
            verdicts: array of integers:
                1 = STEGO_DETECTED
                0 = CLEAN
                -1 = UNCERTAIN
            is_uncertain: boolean mask of uncertain predictions.
    """
    scores = np.asarray(scores, dtype=float)
    verdicts = np.zeros(len(scores), dtype=int)

    if uncertainty_margin > 0.0:
        lower_bound = max(0.0, threshold - uncertainty_margin)
        upper_bound = min(1.0, threshold + uncertainty_margin)
        uncertain_mask = (scores >= lower_bound) & (scores <= upper_bound)
        stego_mask = scores > upper_bound
        clean_mask = scores < lower_bound

        verdicts[stego_mask] = 1
        verdicts[clean_mask] = 0
        verdicts[uncertain_mask] = -1
        return verdicts, uncertain_mask
    else:
        verdicts = (scores >= threshold).astype(int)
        return verdicts, np.zeros(len(scores), dtype=bool)


def compute_abstention_evaluation(
    y_true: Union[List[int], np.ndarray],
    y_scores: Union[List[float], np.ndarray],
    threshold: float,
    uncertainty_margin: float = 0.05,
) -> Dict[str, Any]:
    """
    Evaluate detector performance with abstention on uncertain cases.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_scores = np.asarray(y_scores, dtype=float)
    n_total = len(y_true)

    verdicts, is_uncertain = apply_decision_rule(
        y_scores, threshold=threshold, uncertainty_margin=uncertainty_margin
    )

    n_uncertain = int(np.sum(is_uncertain))
    n_decisive = n_total - n_uncertain
    coverage = (n_decisive / n_total * 100.0) if n_total > 0 else 0.0

    if n_decisive > 0:
        decisive_mask = ~is_uncertain
        selective_metrics = compute_classification_metrics(
            y_true=y_true[decisive_mask],
            y_pred=verdicts[decisive_mask],
            y_scores=y_scores[decisive_mask]
        )
    else:
        selective_metrics = {
            "accuracy": None, "precision": None, "recall": None,
            "f1_score": None, "false_positive_rate": None,
            "false_negative_rate": None, "p_e": None, "roc_auc": None
        }

    return {
        "threshold": threshold,
        "uncertainty_margin": uncertainty_margin,
        "uncertain_band": [
            round(max(0.0, threshold - uncertainty_margin), 4),
            round(min(1.0, threshold + uncertainty_margin), 4)
        ],
        "total_samples": n_total,
        "decisive_samples": n_decisive,
        "uncertain_samples": n_uncertain,
        "coverage_pct": round(coverage, 2),
        "selective_metrics": selective_metrics
    }


def select_abstention_thresholds(
    y_val_true: Union[List[int], np.ndarray],
    y_val_scores: Union[List[float], np.ndarray],
    alpha: float = 0.01,
    beta: float = 0.05,
    rule_positive: Optional[Union[List[bool], np.ndarray]] = None,
) -> Dict[str, Any]:
    """
    Two-sided (abstaining) thresholds from VALIDATION data, controlling class-conditional
    error rates instead of accuracy, so the result does not depend on the class mix:

        stego_threshold = smallest t with (1 + #{clean: R or s >= t}) / (n_clean + 1) <= alpha
        clean_threshold = largest  t with (1 + #{stego: not R and s < t}) / (n_stego + 1) <= beta

    R (`rule_positive`) marks images a rule outside the band already calls STEGO (the
    payload-structure rule). With R, alpha and beta bound the false-alarm and miss rates of
    the whole policy; without it (all False) they bound the score band alone.

    The +1 terms are the split-conformal correction: under exchangeability of validation and
    future images of the same class, P(clean image scored >= stego_threshold) <= alpha and
    P(stego image scored < clean_threshold) <= beta. Scores in between are UNCERTAIN.

    If a target cannot be met (e.g. alpha < 1 / (n_clean + 1)) that side is disabled
    (threshold None) and reported. If the thresholds cross, there is no uncertainty region
    and the clean threshold is lowered to the STEGO threshold; both bounds then still hold.
    """
    y = np.asarray(y_val_true, dtype=int)
    s = np.asarray(y_val_scores, dtype=float)
    if len(y) != len(s):
        raise ValueError("y_val_true and y_val_scores must have the same length.")
    if not np.all(np.isfinite(s)):
        raise ValueError("validation scores contain NaN or infinite values")
    if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0):
        raise ValueError("alpha and beta must lie in (0, 1)")
    r = np.zeros(len(y), dtype=bool) if rule_positive is None else np.asarray(rule_positive, dtype=bool)
    if len(r) != len(y):
        raise ValueError("rule_positive must have one entry per validation image")
    if np.sum(y == 0) == 0 or np.sum(y == 1) == 0:
        raise ValueError("both classes are needed to fit abstention thresholds")
    n0, n1 = int(np.sum(y == 0)), int(np.sum(y == 1))
    clean_rule_fp = int(np.sum(r & (y == 0)))
    # Only band-decided images enter the band counts.
    clean = np.sort(s[(y == 0) & ~r])
    stego = np.sort(s[(y == 1) & ~r])
    clean_all, stego_all = s[y == 0], s[y == 1]

    # STEGO side: candidates are the clean scores themselves and just above the maximum.
    stego_t = None
    # 1e-4 above the top clean score is the next value of the 4-dp rounded confidence.
    top = (clean[-1] if len(clean) else np.max(s)) + 1e-4
    for t in np.unique(np.r_[clean_all, stego_all, top]):
        exceed = len(clean) - np.searchsorted(clean, t, side="left") + clean_rule_fp
        if (1 + exceed) / (n0 + 1) <= alpha:
            stego_t = float(t)
            break
    # CLEAN side: largest t such that few stego scores are strictly below t.
    clean_t = None
    for t in np.unique(np.r_[stego_all, clean_all, top])[::-1]:
        below = np.searchsorted(stego, t, side="left")             # band stego scores < t
        if (1 + below) / (n1 + 1) <= beta:
            clean_t = float(t)
            break

    crossed = stego_t is not None and clean_t is not None and clean_t > stego_t
    if crossed:
        clean_t = stego_t

    def rate(mask_count, n):
        return round(mask_count / n, 6) if n else None

    far = rate(int(np.sum(clean >= stego_t)) + clean_rule_fp if stego_t is not None
               else clean_rule_fp, n0)
    miss = rate(int(np.sum(stego < clean_t)), n1) if clean_t is not None else 0.0
    lo = clean_t if clean_t is not None else -np.inf
    hi = stego_t if stego_t is not None else np.inf
    return {
        "alpha": alpha,
        "beta": beta,
        "stego_threshold": stego_t,
        "clean_threshold": clean_t,
        "stego_side_feasible": stego_t is not None,
        "clean_side_feasible": clean_t is not None,
        "min_achievable_alpha": round(1 / (n0 + 1), 6),
        "min_achievable_beta": round(1 / (n1 + 1), 6),
        "crossed": bool(crossed),
        "rule_counted": rule_positive is not None,
        "rule_positive_clean": clean_rule_fp,
        "rule_positive_stego": int(np.sum(r & (y == 1))),
        "n_clean": n0,
        "n_stego": n1,
        # In-sample rates on the validation data the thresholds were fitted on.
        "clean_false_alarm_rate": far,
        "stego_miss_rate": miss,
        "clean_abstention_rate": rate(int(np.sum((clean >= lo) & (clean < hi))), n0),
        "stego_abstention_rate": rate(int(np.sum((stego >= lo) & (stego < hi))), n1),
    }


def save_threshold_config(config: Dict[str, Any], filepath: Union[str, Path]) -> None:
    """Save frozen threshold configuration to JSON."""
    p = Path(filepath)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def load_threshold_config(filepath: Union[str, Path]) -> Dict[str, Any]:
    """Load frozen threshold configuration from JSON."""
    p = Path(filepath)
    if not p.is_file():
        raise FileNotFoundError(f"Threshold config file '{filepath}' not found.")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)
