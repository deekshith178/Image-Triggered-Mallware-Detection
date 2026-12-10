"""
StegoShield Probability Calibration & Reliability Assessment Module

Assesses whether detector scores can legitimately be interpreted as probabilities,
implements post-hoc probability calibration strictly on VALIDATION data, and
evaluates calibration using Brier score and Expected Calibration Error (ECE).
"""

import math
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression


PROBABILITY_INTERPRETATION_ASSESSMENT = """
================================================================================
Senior Machine Learning Assessment: Steganalysis Scores as Probabilities
================================================================================

Can raw detector scores in StegoShield be legitimately interpreted as true
Bayesian posterior probabilities P(stego | image)?

1. Chi-Square Attack:
   - Output: 1.0 - p_value.
   - Under the null hypothesis H0 (clean cover), p-values are uniformly distributed
     on [0, 1]. A low p-value indicates that the observed Pair-of-Values frequency
     is unlikely under H0.
   - STATISTICAL REALITY: 1.0 - p is a tail probability under H0, NOT the posterior
     probability P(stego | x). Equating 1.0 - p to a confidence score severely
     distorts calibration and misrepresents uncertainty.

2. RS Analysis & Sample Pair Analysis (SPA):
   - Output: Estimated payload rate in bits per pixel slot (bpp in [0.0, 1.0]).
   - STATISTICAL REALITY: Estimated payload is a physical embedding quantity,
     not a classification probability. An image with an estimated payload of 0.05 bpp
     can be 99.9% certain to contain stego if the cover texture is smooth, or
     uncertain if the cover is highly textured.

3. Spatial Deep Learning (SRNet):
   - Output: Softmax normalized exponential scores [p0, p1] from the final linear layer.
   - STATISTICAL REALITY: As established by Guo et al. (2017) ("On Calibration of
     Modern Neural Networks"), deep neural networks with batch normalization and
     residual blocks produce severely overconfident softmax scores. Furthermore,
     training under a 1:3 class imbalance (75% stego) shifts the implicit prior.
     Raw softmax values cannot be treated as calibrated Bayesian probabilities.

4. Multi-Branch Ensemble:
   - Output: Heuristic weighted linear combination of branch scores.
   - STATISTICAL REALITY: Weighted fusion of heterogeneous statistics (tail p-values,
     payload rates, softmax outputs) yields an ordinal anomaly score, NOT a
     principled probability.

CONCLUSION:
None of the raw detector scores can legitimately be interpreted as calibrated
posterior probabilities. Calibration must be applied post-hoc using held-out
VALIDATION data.
================================================================================
"""


def compute_brier_score(
    y_true: Union[List[int], np.ndarray],
    y_probs: Union[List[float], np.ndarray],
) -> Optional[float]:
    """
    Compute Brier Score: Mean squared error between predicted probabilities and binary labels.
    Range: [0.0, 1.0]. Lower is better (0.0 = perfect calibration, 0.25 = uninformative guessing on balanced data).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_probs = np.asarray(y_probs, dtype=float)

    if len(y_true) == 0 or len(y_true) != len(y_probs):
        return None

    if not np.all(np.isfinite(y_probs)):
        return None

    # Clip probabilities to [0.0, 1.0]
    p = np.clip(y_probs, 0.0, 1.0)
    brier = float(np.mean((p - y_true) ** 2))
    return round(brier, 5)


def compute_ece(
    y_true: Union[List[int], np.ndarray],
    y_probs: Union[List[float], np.ndarray],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """
    Compute Expected Calibration Error (ECE) and bin reliability statistics.

    ECE = sum_{m=1}^M (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    y_true = np.asarray(y_true, dtype=float)
    y_probs = np.asarray(y_probs, dtype=float)

    if len(y_true) == 0 or len(y_true) != len(y_probs) or not np.all(np.isfinite(y_probs)):
        return {
            "ece": None,
            "mce": None,
            "bins": []
        }

    probs = np.clip(y_probs, 0.0, 1.0)
    n_samples = len(y_true)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_data = []
    ece = 0.0
    max_ce = 0.0

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            in_bin = (probs >= low) & (probs <= high)
        else:
            in_bin = (probs >= low) & (probs < high)

        bin_count = int(np.sum(in_bin))
        if bin_count > 0:
            avg_conf = float(np.mean(probs[in_bin]))
            avg_acc = float(np.mean(y_true[in_bin]))
            diff = abs(avg_acc - avg_conf)

            ece += (bin_count / n_samples) * diff
            max_ce = max(max_ce, diff)

            bin_data.append({
                "bin_index": i,
                "range": [round(float(low), 2), round(float(high), 2)],
                "count": bin_count,
                "confidence": round(avg_conf, 4),
                "accuracy": round(avg_acc, 4),
                "calibration_error": round(float(diff), 4)
            })
        else:
            bin_data.append({
                "bin_index": i,
                "range": [round(float(low), 2), round(float(high), 2)],
                "count": 0,
                "confidence": None,
                "accuracy": None,
                "calibration_error": None
            })

    return {
        "ece": round(float(ece), 4),
        "mce": round(float(max_ce), 4),
        "n_bins": n_bins,
        "bins": bin_data
    }


class ProbabilityCalibrator:
    """
    Post-hoc probability calibration fitted strictly on validation data.
    Supports Platt Scaling (Logistic Regression) and Isotonic Regression.
    """

    def __init__(self, method: str = "platt"):
        self.method = method.lower().strip()
        if self.method not in ("platt", "isotonic"):
            raise ValueError(f"Unknown calibration method: '{method}'. Supported: 'platt', 'isotonic'")
        self.is_fitted = False
        self.model = None
        self.params: Dict[str, Any] = {}

    def fit(
        self,
        y_val_scores: Union[List[float], np.ndarray],
        y_val_true: Union[List[int], np.ndarray],
    ) -> "ProbabilityCalibrator":
        """
        Fit calibrator on validation data.
        """
        scores = np.asarray(y_val_scores, dtype=float).reshape(-1, 1)
        labels = np.asarray(y_val_true, dtype=int)

        unique_labels = np.unique(labels)
        if len(unique_labels) < 2:
            raise ValueError(f"Cannot calibrate with fewer than 2 classes in validation set. Found: {unique_labels}")

        if not np.all(np.isfinite(scores)):
            raise ValueError("Validation scores contain NaN or Inf values.")

        if self.method == "platt":
            # Platt scaling: LogisticRegression on single feature (score)
            lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
            lr.fit(scores, labels)
            self.model = lr
            self.params = {
                "method": "platt",
                "coef": float(lr.coef_[0][0]),
                "intercept": float(lr.intercept_[0]),
                "n_samples": len(labels)
            }
        elif self.method == "isotonic":
            # Isotonic Regression: non-parametric isotonic fit
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            iso.fit(scores.ravel(), labels)
            self.model = iso
            self.params = {
                "method": "isotonic",
                "n_samples": len(labels),
                "thresholds": [round(float(x), 4) for x in iso.X_thresholds_[:10]],
                # The full step function, so a saved calibrator can be reloaded exactly.
                "x_thresholds": [float(x) for x in iso.X_thresholds_],
                "y_thresholds": [float(y) for y in iso.y_thresholds_],
            }

        self.is_fitted = True
        return self

    def predict_proba(
        self,
        scores: Union[List[float], np.ndarray],
    ) -> np.ndarray:
        """
        Transform raw scores into calibrated probabilities.
        """
        if not self.is_fitted:
            raise RuntimeError("ProbabilityCalibrator must be fitted before predict_proba.")

        scores_arr = np.asarray(scores, dtype=float)
        if len(scores_arr) == 0:
            return np.array([], dtype=float)

        scores_2d = scores_arr.reshape(-1, 1)

        if self.method == "platt":
            # Positive class probability
            probs = self.model.predict_proba(scores_2d)[:, 1]
        elif self.method == "isotonic":
            if self.model is not None:
                probs = self.model.predict(scores_arr.ravel())
            else:
                # Reloaded from JSON: the same piecewise-linear map, clipped at the ends
                # like IsotonicRegression(out_of_bounds="clip").
                probs = np.interp(scores_arr.ravel(), self.params["x_thresholds"],
                                  self.params["y_thresholds"])

        return np.clip(probs, 0.0, 1.0)

    def save(self, filepath: Union[str, Path]) -> None:
        """Save fitted calibration parameters to JSON."""
        if not self.is_fitted:
            raise RuntimeError("Cannot save unfitted calibrator.")
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.params, f, indent=2)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "ProbabilityCalibrator":
        """Load calibration model from JSON parameters."""
        p = Path(filepath)
        if not p.is_file():
            raise FileNotFoundError(f"Calibrator parameter file '{filepath}' not found.")
        with open(p, "r", encoding="utf-8") as f:
            params = json.load(f)

        calibrator = cls(method=params["method"])
        if params["method"] == "platt":
            lr = LogisticRegression()
            lr.coef_ = np.array([[params["coef"]]])
            lr.intercept_ = np.array([params["intercept"]])
            lr.classes_ = np.array([0, 1])
            calibrator.model = lr
        elif params["method"] == "isotonic":
            if not (params.get("x_thresholds") and params.get("y_thresholds")):
                raise ValueError("isotonic calibrator file lacks x_thresholds/y_thresholds "
                                 "(saved by an older version); refit it on validation data")
        calibrator.params = params
        calibrator.is_fitted = True
        return calibrator
