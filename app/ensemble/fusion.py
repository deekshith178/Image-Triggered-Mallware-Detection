"""
Ensemble Fusion & Decision Layer for StegoShield

Combines Classical statistical methods, Spatial Deep Learning (SRNet), and JPEG DL (JPEGNet)
outputs into a unified confidence score, verdict, and explainability response.

Two representations are deliberately kept separate here:

* The **classical branch** receives the luma plane and evaluates individual RGB channels to
  avoid dilution of multi-channel LSB modifications.
* The **deep branch** receives full **RGB**. Payloads in this dataset are embedded across
  all three LSB planes; collapsing to luma mixes those planes and destroys the very signal
  SRNet exists to find.

Fusion formula (see `fuse_scores` and docs/ensemble_explainability.md)
---------------------------------------------------------------------
    W        = FUSION_WEIGHTS_JPEG if the JPEG branch produced a valid score, else FUSION_WEIGHTS
    A        = branches in W whose score is available, finite and in [0, 1]
    w_i      = W[i] / sum(W[j] for j in A)                       (renormalised over A)
    conf     = round(sum(w_i * s_i for i in A), 4)
    verdict  = STEGO_DETECTED if conf >= 0.55, UNCERTAIN if conf >= 0.35, else CLEAN

The branch scores are *not* on a common scale: the classical score is a three-level vote
(0 / 0.5 / 1) and the deep scores are uncalibrated softmax outputs. `confidence` is
therefore a heuristic decision score, not a probability.

A branch is excluded (absent from `fusion_weights`, listed with a reason in
`fusion.components`) when it has no trained checkpoint, raises, or returns a non-finite or
out-of-range score. Excluding is deliberate: an untrained network's output is noise, and
noise at any non-zero weight still moves the verdict. Any exclusion of an expected branch
sets `degraded: true`. If no branch is usable the analysis fails with
`NoValidDetectorError` instead of inventing a verdict.

Payload-structure override (not part of the weighted fusion)
-----------------------------------------------------------
    payload_structure = prefix_lsb_text on the decoded RGB pixels (spatial-domain input only)
    if its text evidence E >= PAYLOAD_EVIDENCE_THRESHOLD:  verdict = STEGO_DETECTED

`confidence` stays the fused score above; the override is reported in `verdict_override`
with its reason. The check assumes sequential LSB replacement from pixel (0, 0) with a text
payload, the embedding in this project's dataset; it is not a general steganalysis method,
so it can only raise the verdict.

Final verdict: decision policy (app/ensemble/decision_policy.py)
----------------------------------------------------------------
The top-level `verdict` comes from the configured `DecisionPolicy`, reported in `decision`
with its rule and reason codes. It applies the payload rule, then abstains (UNCERTAIN) when
a required branch is unavailable, a score is non-finite, the input is outside the validated
scope (JPEG, < 256 px, or an upscaled pixel grid per app/ensemble/resampling.py) or the
thresholds were fitted for another checkpoint, and otherwise applies the score
band. `fusion.thresholds` / `fusion.verdict` are that policy's band; `decision.legacy` is the
pre-policy verdict (band 0.55 / 0.35 plus the payload rule) for comparison.
"""

import math
import os
import time
import torch
import numpy as np
from PIL import Image

from app.classical import analyze_classical, analyze_rs
from app.classical.sequential_lsb import analyze_prefix_lsb_text
from app.threat import threat_analysis
from app.spatial_dl.locator import locate_payload
from app.spatial_dl import predict_spatial_dl, load_spatial_model
from app.spatial_dl.predict import _to_tensor, spatial_windows
from app.jpeg_dl import predict_jpeg_dl
from app.jpeg_dl.dctr_detector import predict_dctr
from app.explain import generate_gradcam_overlay
from app.explain.gradcam import (HEATMAP_CAVEAT, GradCAMUnsupported, heatmap_to_rgba,
                                 png_b64, resolve_gradcam_layer)
from app.explain.localization import (LocalizationUnavailable, localization_response,
                                      localize_regions)
from app.ensemble import decision_policy as dp
from app.ensemble.resampling import resampling_evidence

DISCLAIMER = ("This system detects the statistical presence of hidden data. It does not "
              "analyze or confirm malicious payload execution.")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Must match app.main.EXPLAIN_DIR — the writer and the /explain reader have to agree on one
# location, so both resolve against the project root rather than the process CWD.
EXPLAIN_DIR = os.path.join(PROJECT_ROOT, "app", "explain", "output")

# --- Fusion configuration ------------------------------------------------------------------
# These are the values calibrated on 2026-10-07 (PROGRESS.md). They are hand-set, not
# learned; change them only together with a measured evaluation.
FUSION_WEIGHTS = {"spatial_dl": 0.60, "classical": 0.40}
FUSION_WEIGHTS_JPEG = {"spatial_dl": 0.45, "jpeg_dl": 0.35, "classical": 0.20}
STEGO_THRESHOLD = 0.55
UNCERTAIN_THRESHOLD = 0.35

# Classical consensus verdict -> fusion score.
CLASSICAL_VOTE = {"STEGO_DETECTED": 1.0, "UNCERTAIN": 0.5, "CLEAN": 0.0}

# Per-channel RS escalation thresholds (bits per pixel), unchanged from the 2026-10-07
# calibration.
CHANNEL_RS_STEGO = 0.05
CHANNEL_RS_CLEAN = 0.02

BRANCHES = ("classical", "spatial_dl", "jpeg_dl")

# Payload-structure override: text evidence (log10 GLR) at or above this raises the verdict
# to STEGO_DETECTED. 5.0 is the detector's own default cut, chosen on validation data that
# included textured covers (docs/sequential_lsb_detector.md). The lower evaluation threshold
# frozen on val (E >= 1.17) is not used here: it relied on this dataset's black top rows.
PAYLOAD_EVIDENCE_THRESHOLD = dp.DEFAULT_PAYLOAD_EVIDENCE_THRESHOLD
PAYLOAD_ASSUMPTION = ("sequential LSB replacement from pixel (0,0) in raster order with a "
                      "text-like payload (the embedding used by this project's dataset); "
                      "not a general steganalysis method")

# What each fused score means, its range, and what happens when it is missing. Returned in
# every response so a consumer never has to guess.
SCORE_DEFINITIONS = {
    "classical": {
        "score": "classical consensus vote",
        "range": [0.0, 1.0],
        "values": [0.0, 0.5, 1.0],
        "meaning": ("Vote from Chi-Square, RS and SPA on luma (two or more flags = 1.0, one "
                    "corroborated flag = 0.5, none = 0.0), escalated to 1.0 when RS on any "
                    "single R/G/B plane estimates >= 0.05 bpp. The RS payload estimate shown "
                    "next to it is reported for context and is not itself fused."),
        "missing_policy": "excluded and degraded=true if the classical detectors raise",
    },
    "spatial_dl": {
        "score": "max-over-tiles softmax P(stego)",
        "range": [0.0, 1.0],
        "meaning": ("SRNet/ZhuNet softmax output for the most suspicious 256x256 tile. "
                    "Uncalibrated; the max over several tiles raises clean-image scores."),
        "missing_policy": ("excluded and degraded=true if no trained checkpoint is loaded, "
                           "inference raises, or the score is non-finite/out of range"),
    },
    "jpeg_dl": {
        "score": "softmax P(stego)",
        "range": [0.0, 1.0],
        "meaning": "JPEGNet output; only applicable to JPEG input.",
        "missing_policy": ("not applicable to PNG/BMP input; for JPEG input excluded and "
                           "degraded=true without a trained checkpoint"),
    },
    "payload_structure": {
        "score": "prefix_lsb_text evidence E (log10 likelihood ratio); score = E / (E + 5)",
        "range": [0.0, 1.0],
        "meaning": ("Whether the LSB stream of the first 32,768 raster-order pixels decodes "
                    "to text. Not fused: E >= 5 raises the verdict to STEGO_DETECTED; below "
                    "that it has no effect. Assumes " + PAYLOAD_ASSUMPTION + "."),
        "missing_policy": ("not applicable to JPEG input; if it raises, it is reported "
                           "unavailable, the verdict is not overridden and degraded=true"),
    },
}


class NoValidDetectorError(RuntimeError):
    """No detector produced a usable score, so no verdict can be formed."""


class ExplainUnavailable(RuntimeError):
    """A requested window cannot be explained; `status_code` and `detail` say why."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _valid_score(value):
    """Return (float_score, None) or (None, reason) for a candidate branch score."""
    if value is None:
        return None, "no score"
    if isinstance(value, bool):
        return None, "score is a boolean, not a number"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None, f"score {value!r} is not numeric"
    if not math.isfinite(f):
        return None, f"score {f} is not finite"
    if not 0.0 <= f <= 1.0:
        return None, f"score {f} is outside [0, 1]"
    return f, None


def verdict_for(confidence: float) -> str:
    if confidence >= STEGO_THRESHOLD:
        return "STEGO_DETECTED"
    if confidence >= UNCERTAIN_THRESHOLD:
        return "UNCERTAIN"
    return "CLEAN"


def fuse_scores(scores: dict, base_weights: dict, exclusion_reasons: dict = None) -> dict:
    """
    Weighted mean of the usable branch scores, renormalised over the branches that are usable.

    Args:
        scores: branch -> score (or None when the branch did not produce one).
        base_weights: branch -> weight before renormalisation. Branches absent here are
            reported as not part of the weight set.
        exclusion_reasons: branch -> why its score is None (shown to the user).

    Returns:
        {"confidence", "verdict", "fusion_weights", "components"} where `components` lists
        every branch in `scores` or `base_weights` with its score, base weight, normalised
        weight, contribution (weight * score) and, if excluded, the reason.

    Raises NoValidDetectorError when no weighted branch has a usable score.
    """
    exclusion_reasons = exclusion_reasons or {}
    for name, w in base_weights.items():
        if not (isinstance(w, (int, float)) and math.isfinite(w) and w > 0):
            raise ValueError(f"fusion weight for {name!r} must be a positive finite number, got {w!r}")

    usable, reasons = {}, {}
    for name in base_weights:
        value, problem = _valid_score(scores.get(name))
        if problem is None:
            usable[name] = value
        else:
            reasons[name] = exclusion_reasons.get(name) or problem

    if not usable:
        raise NoValidDetectorError(
            "no detector produced a usable score: "
            + "; ".join(f"{k}: {v}" for k, v in reasons.items()))

    total = sum(base_weights[k] for k in usable)
    weights = {k: base_weights[k] / total for k in usable}
    raw = sum(weights[k] * usable[k] for k in usable)
    confidence = round(float(min(max(raw, 0.0), 1.0)), 4)

    components = []
    for name in list(dict.fromkeys([*BRANCHES, *scores, *base_weights])):
        if name not in scores and name not in base_weights:
            continue
        entry = {"branch": name, "base_weight": base_weights.get(name)}
        if name in usable:
            entry.update(included=True, score=round(usable[name], 4),
                         weight=round(weights[name], 4),
                         contribution=round(weights[name] * usable[name], 4))
        else:
            value, _ = _valid_score(scores.get(name))
            entry.update(included=False, score=None if value is None else round(value, 4),
                         weight=0.0, contribution=0.0,
                         reason=reasons.get(name) or exclusion_reasons.get(name)
                         or "not part of this weight set")
        components.append(entry)

    return {
        "confidence": confidence,
        # Threshold the reported (rounded) value so verdict and confidence never disagree.
        "verdict": verdict_for(confidence),
        "fusion_weights": {k: round(v, 4) for k, v in weights.items()},
        "components": components,
    }


class EnsembleDetector:
    """
    Ensemble Steganography Detector combining multi-branch signals into a unified verdict.
    """

    def __init__(
        self,
        spatial_model_path: str = "models/spatial_srnet.pt",
        jpeg_model_path: str = "models/jpeg_dl.pt",
        decision_policy: "dp.DecisionPolicy" = None,
        robust_spatial_model_path: str = None,
        locator_model_path: str = None,
        jpeg_dctr_model_path: str = None,
        jpeg_cnn_model_path: str = None,
    ):
        self.spatial_model_path = spatial_model_path
        self.jpeg_model_path = jpeg_model_path
        # Optional report-only models (StegoShield_Colab_Models.ipynb); None = not configured.
        self.robust_spatial_model_path = robust_spatial_model_path
        self.locator_model_path = locator_model_path
        # Display-only DCTR JPEG detector (tools/train_jpeg_dctr.py); None = not configured.
        self.jpeg_dctr_model_path = jpeg_dctr_model_path
        # EfficientNet JPEG detector (StegoShield_Colab_JPEG_CNN_alaska2.ipynb); None = not configured.
        self.jpeg_cnn_model_path = jpeg_cnn_model_path
        # None: read the configured policy file on each analysis (cached by mtime), so a
        # re-fitted policy applies without a restart. Tests pass an explicit policy.
        self.decision_policy = decision_policy

    def current_policy(self):
        """Return (DecisionPolicy, problem_or_None) in force for the next analysis."""
        if self.decision_policy is not None:
            return self.decision_policy, None
        return dp.load_policy(dp.policy_path(PROJECT_ROOT))

    def _spatial_checkpoint_sha256(self):
        path = self.spatial_model_path
        if not os.path.isabs(path):
            path = os.path.join(PROJECT_ROOT, path)
        return dp.file_sha256(path)

    @staticmethod
    def _load_rgb(image_input):
        """Return (rgb_uint8_array, is_jpeg). RGB is the canonical form; luma is derived."""
        if isinstance(image_input, str):
            img = Image.open(image_input).convert('RGB')
            is_jpeg = image_input.lower().endswith(('.jpg', '.jpeg'))
        elif isinstance(image_input, Image.Image):
            is_jpeg = (getattr(image_input, 'format', None) or 'PNG').upper() in ('JPEG', 'JPG')
            img = image_input.convert('RGB')
        elif isinstance(image_input, np.ndarray):
            arr = image_input
            if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (1, 3, 4)):
                raise ValueError(f"expected an (H, W), (H, W, 3) or (H, W, 4) array, got shape {arr.shape}")
            if arr.shape[0] < 1 or arr.shape[1] < 1:
                raise ValueError(f"image has no pixels (shape {arr.shape})")
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            if arr.dtype != np.uint8:
                if not np.all(np.isfinite(arr)):
                    raise ValueError("image array contains NaN or infinite values")
                arr = (arr * 255.0).astype(np.uint8) if arr.max() <= 1.0 else arr.astype(np.uint8)
            img = Image.fromarray(arr).convert('RGB')
            is_jpeg = False
        else:
            raise TypeError(f"Unsupported image_input type: {type(image_input)}")

        return np.array(img, dtype=np.uint8), is_jpeg

    # --- Branches -------------------------------------------------------------------------

    @staticmethod
    def _run_classical(rgb_np: np.ndarray, luma_np: np.ndarray):
        """Return (branch_result_dict, fusion_score_or_None, error_or_None)."""
        try:
            classical_res = analyze_classical(luma_np)

            # Multi-channel RS analysis: evaluating individual RGB channels prevents
            # dilution from RGB->luma conversion for payloads embedded across colour planes.
            # Copy so the luma result returned by analyze_classical is never mutated.
            primary = dict(classical_res.get(
                "rs_analysis", {"method": "rs_analysis", "estimated_payload": 0.0, "flagged": False}))
            primary_channel = "luma"
            consensus = classical_res.get("consensus_verdict", "CLEAN")

            if rgb_np.ndim == 3 and rgb_np.shape[2] >= 3:
                channel_rs = [analyze_rs(rgb_np[:, :, c]) for c in range(3)]
                best_idx = int(np.argmax([r["estimated_payload"] for r in channel_rs]))
                best = channel_rs[best_idx]
                if best["estimated_payload"] > primary["estimated_payload"]:
                    primary = dict(best)
                    primary_channel = "RGB"[best_idx]
                if best["estimated_payload"] >= CHANNEL_RS_STEGO:
                    primary["flagged"] = True
                    consensus = "STEGO_DETECTED"
                elif (best["estimated_payload"] < CHANNEL_RS_CLEAN
                      and not classical_res.get("chi_square", {}).get("flagged", False)):
                    consensus = "CLEAN"

            estimate = float(primary["estimated_payload"])
            if not math.isfinite(estimate):
                raise ValueError(f"RS payload estimate is not finite ({estimate})")
            if consensus not in CLASSICAL_VOTE:
                raise ValueError(f"unknown classical consensus {consensus!r}")

            result = {
                "method": primary["method"],
                "channel": primary_channel,
                "estimated_payload": round(estimate, 4),
                "flagged": bool(primary["flagged"]),
                "consensus_verdict": consensus,
                "available": True,
            }
            return result, CLASSICAL_VOTE[consensus], None
        except Exception as e:  # isolate: one failing branch must not take down the others
            # `estimated_payload` is omitted (not None) so consumers that test for the key
            # do not try to coerce a missing value.
            return ({"method": "rs_analysis", "flagged": False, "consensus_verdict": "UNAVAILABLE",
                     "available": False, "error": str(e)}, None, f"classical detectors failed: {e}")

    def _run_spatial(self, rgb_np: np.ndarray):
        """Return (raw_predict_result_or_None, branch_dict, fusion_score_or_None, reason)."""
        try:
            res = predict_spatial_dl(rgb_np, model_path=self.spatial_model_path, tiled=True)
        except Exception as e:
            branch = {"model": "SRNet", "score": None, "flagged": False, "weights_loaded": False,
                      "tiles_scored": 0, "crop_mode": None, "winning_tile": None,
                      "available": False, "error": str(e)}
            return None, branch, None, f"spatial inference failed: {e}"

        trained = bool(res.get("weights_loaded", False))
        not_applicable = res.get("score") is None and res.get("excluded_reason")
        branch = {
            "model": res["model"],
            "score": None if not_applicable else round(float(res["score"]), 4),
            "flagged": bool(res["flagged"]),
            "weights_loaded": trained,
            "tiles_scored": res["tiles_scored"],
            "crop_mode": res["crop_mode"],
            "winning_tile": res["winning_tile"],
            "winning_tile_original": res.get("winning_tile_original"),
            "tile_scores": res.get("tile_scores"),
            "skipped_tiles": res.get("skipped_tiles", []),
            "near_uniform_min_fraction": res.get("near_uniform_min_fraction"),
            "aggregation": res.get("aggregation", "max over tiles"),
            "available": trained and not not_applicable,
        }
        if not trained:
            return res, branch, None, "no trained spatial checkpoint (untrained output is noise)"
        if not_applicable:
            # Normal, not a failure: the image has no tile SRNet can say anything about.
            branch.update(not_applicable=True, excluded_reason=res["excluded_reason"])
            return res, branch, None, res["excluded_reason"]
        return res, branch, res["score"], None

    def _run_jpeg(self, luma_np: np.ndarray, is_jpeg: bool):
        """Return (branch_dict, fusion_score_or_None, reason)."""
        if not is_jpeg:
            return ({"applicable": False, "reason": "input is spatial domain (PNG/BMP), not JPEG"},
                    None, "not applicable to non-JPEG input")
        try:
            res = predict_jpeg_dl(luma_np, model_path=self.jpeg_model_path)
        except Exception as e:
            return ({"applicable": True, "available": False, "weights_loaded": False,
                     "error": str(e)}, None, f"JPEG inference failed: {e}")
        trained = bool(res.get("weights_loaded", False))
        branch = {
            "applicable": True,
            "model": res["model"],
            "score": round(float(res["score"]), 4),
            "flagged": bool(res["flagged"]),
            "weights_loaded": trained,
            "available": trained,
        }
        if not trained:
            return branch, None, "no trained JPEG checkpoint"
        return branch, res["score"], None

    @staticmethod
    def _run_payload_structure(rgb_np: np.ndarray, is_jpeg: bool):
        """Return (branch_dict, fired, error_or_None). Never fused; can only raise the verdict."""
        role = "verdict override only; not part of the weighted fusion"
        if is_jpeg:
            # JPEG decoding does not preserve pixel LSBs, so a sequential LSB stream is moot.
            return ({"method": "prefix_lsb_text", "applicable": False, "role": role,
                     "reason": "input is JPEG; decoded pixel LSBs do not carry a spatial payload"},
                    False, None)
        try:
            res = analyze_prefix_lsb_text(rgb_np)
            evidence = float(res["evidence"])
            if not math.isfinite(evidence):
                raise ValueError(f"text evidence is not finite ({evidence})")
        except Exception as e:  # isolate, like the other branches
            return ({"method": "prefix_lsb_text", "applicable": True, "available": False,
                     "role": role, "error": str(e)}, False, f"payload-structure check failed: {e}")
        fired = evidence >= PAYLOAD_EVIDENCE_THRESHOLD
        branch = {
            "method": "prefix_lsb_text",
            "applicable": True,
            "available": True,
            "role": role,
            "score": round(float(res["score"]), 4),
            "evidence": round(evidence, 4),
            "evidence_threshold": PAYLOAD_EVIDENCE_THRESHOLD,
            "flagged": bool(fired),
            "inspected_pixels": res["inspected_pixels"],
            "best": res["best"],
            "assumption": PAYLOAD_ASSUMPTION,
        }
        return branch, fired, None

    def _resolve(self, path):
        if not path:
            return None
        return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)

    def _run_jpeg_dctr(self, is_jpeg: bool, jpeg_source, role: str, warnings: list) -> dict:
        """Display-only DCTR JPEG detector; needs the original JPEG bytes or path."""
        path = self._resolve(self.jpeg_dctr_model_path)
        if not path or not os.path.isfile(path):
            return {"available": False, "installed": False, "role": role,
                    "reason": "not installed (train with tools/train_jpeg_dctr.py)"}
        if not is_jpeg:
            return {"available": False, "installed": True, "role": role,
                    "reason": "not applicable: input is not JPEG"}
        if jpeg_source is None:
            return {"available": False, "installed": True, "role": role,
                    "reason": "original JPEG data not provided (needed for the decoded luma and quantisation table)"}
        try:
            return {"available": True, "installed": True, "role": role,
                    **predict_dctr(jpeg_source, path),
                    "caveat": ("trained and tested on the ALASKA dataset only (grayscale quality-75 "
                               "JPEGs; J-UNIWARD, UERD, nsF5 at 0.4 bpnzAC). It decides the verdict only "
                               "inside that scope, when the policy has a JPEG rule")}
        except ValueError as e:  # unusable input for DCTR (too small, odd colour mode)
            return {"available": False, "installed": True, "role": role, "reason": str(e)}
        except Exception as e:
            warnings.append(f"DCTR JPEG detector (display-only) failed: {e}")
            return {"available": False, "installed": True, "role": role, "error": str(e)}

    def _run_jpeg_cnn(self, is_jpeg: bool, jpeg_source, role: str, warnings: list) -> dict:
        """EfficientNet JPEG detector; scores the original JPEG (decoded by libjpeg)."""
        path = self._resolve(self.jpeg_cnn_model_path)
        if not path or not os.path.isfile(path):
            return {"available": False, "installed": False, "role": role,
                    "reason": "not installed (train with StegoShield_Colab_JPEG_CNN_alaska2.ipynb)"}
        if not is_jpeg:
            return {"available": False, "installed": True, "role": role,
                    "reason": "not applicable: input is not JPEG"}
        if jpeg_source is None:
            return {"available": False, "installed": True, "role": role,
                    "reason": "original JPEG data not provided"}
        try:
            from app.jpeg_dl.cnn_detector import predict_jpeg_cnn
            return {"available": True, "installed": True, "role": role,
                    **predict_jpeg_cnn(jpeg_source, path),
                    "caveat": ("trained on ALASKA2 colour 512 px JPEGs (quality 75/90/95; JMiPOD, "
                               "J-UNIWARD, UERD). It decides the verdict only inside the scope the "
                               "policy's JPEG rule validated")}
        except ValueError as e:  # unusable input (not 512 px, not a JPEG)
            return {"available": False, "installed": True, "role": role, "reason": str(e)}
        except Exception as e:
            warnings.append(f"JPEG CNN detector failed: {e}")
            return {"available": False, "installed": True, "role": role, "error": str(e)}

    def _run_report_only(self, rgb_np: np.ndarray, is_jpeg: bool, warnings: list,
                         jpeg_source=None) -> dict:
        """
        Optional new models, shown next to the fused branches but never fused and never part
        of the decision. Missing files are reported as not installed, not as failures.
        """
        role = "report-only; not fused and not part of the verdict"
        out = {}
        if self.jpeg_dctr_model_path is not None:
            out["jpeg_dctr"] = self._run_jpeg_dctr(is_jpeg, jpeg_source, role, warnings)
        if self.jpeg_cnn_model_path is not None:
            out["jpeg_cnn"] = self._run_jpeg_cnn(is_jpeg, jpeg_source, role, warnings)
        robust = self._resolve(self.robust_spatial_model_path)
        if not robust or not os.path.isfile(robust):
            out["spatial_dl_robust"] = {"available": False, "installed": False, "role": role,
                                        "reason": "not installed (train with StegoShield_Colab_Models.ipynb)"}
        elif is_jpeg:
            out["spatial_dl_robust"] = {"available": False, "installed": True, "role": role,
                                        "reason": "not applicable to JPEG input"}
        else:
            try:
                res = predict_spatial_dl(rgb_np, model_path=robust, tiled=True)
                out["spatial_dl_robust"] = {
                    "model": "SRNet (robust)", "available": res.get("score") is not None and bool(res.get("weights_loaded")),
                    "installed": True, "role": role,
                    "score": None if res.get("score") is None else round(float(res["score"]), 4),
                    "tile_scores": res.get("tile_scores"), "tiles_scored": res.get("tiles_scored"),
                    "skipped_tiles": res.get("skipped_tiles"),
                    "winning_tile_original": res.get("winning_tile_original"),
                    "note": "uncalibrated max-over-tiles P(stego); not comparable to the fused confidence"}
            except Exception as e:
                out["spatial_dl_robust"] = {"available": False, "installed": True, "role": role, "error": str(e)}
                warnings.append(f"Robust SRNet (report-only) failed: {e}")
        locator = self._resolve(self.locator_model_path)
        if not locator or not os.path.isfile(locator):
            out["stego_locator"] = {"available": False, "installed": False, "role": role,
                                    "reason": "not installed (train with StegoShield_Colab_Models.ipynb)"}
        elif is_jpeg:
            out["stego_locator"] = {"available": False, "installed": True, "role": role,
                                    "reason": "not applicable to JPEG input"}
        else:
            try:
                out["stego_locator"] = {"installed": True, **locate_payload(rgb_np, locator)}
            except Exception as e:
                out["stego_locator"] = {"available": False, "installed": True, "role": role, "error": str(e)}
                warnings.append(f"Payload locator (report-only) failed: {e}")
        return out

    # --- Explanation ----------------------------------------------------------------------

    def _gradcam(self, rgb_np: np.ndarray, request_id: str, spatial_result: dict):
        """
        Build a Grad-CAM explanation of the exact window that produced the spatial score.

        Returns (gradcam_b64, error_or_None, meta). `meta` carries the heatmap status, the
        target layer, the score recomputed during the explained forward pass, and a
        transparent RGBA heatmap for client-side overlay.
        """
        meta = {"status": "unavailable"}
        try:
            if spatial_result is None:
                return "", "spatial branch did not run", meta
            if spatial_result.get("score") is None and spatial_result.get("excluded_reason"):
                meta["status"] = "not_applicable"
                return "", f"no tile was explained: {spatial_result['excluded_reason']}", meta
            model, device, weights_loaded = load_spatial_model(self.spatial_model_path)
            if not weights_loaded:
                return "", "no trained spatial checkpoint — heatmap would be noise", meta

            try:
                layer_name, target_layer = resolve_gradcam_layer(model)
            except GradCAMUnsupported as e:
                meta["status"] = "unsupported"
                return "", str(e), meta

            in_channels = getattr(model, 'in_channels', 3)
            img_size = getattr(model, 'img_size', 256)

            # Crop, never resize: interpolation averages neighbouring pixels and wipes out
            # the LSB plane the attribution is supposed to localise. `spatial_windows` is the
            # same function predict_spatial_dl scored with, so index i is the same window.
            index = spatial_result.get('winning_tile_index')
            windows = spatial_windows(rgb_np, img_size, tiled=index is not None,
                                      crop_mode=getattr(model, 'crop_mode', 'topleft'))
            crop = windows[index or 0][0]
            if in_channels == 1:
                crop_model = np.array(Image.fromarray(crop).convert('L'), dtype=np.uint8)
                tensor_img = _to_tensor(crop_model)
            else:
                tensor_img = _to_tensor(crop)
            tensor_img = tensor_img.to(device)

            output_png = os.path.join(EXPLAIN_DIR, f"{request_id}.png")
            os.makedirs(EXPLAIN_DIR, exist_ok=True)
            details = {}
            _, gradcam_b64 = generate_gradcam_overlay(
                model=model,
                target_layer=target_layer,
                input_tensor=tensor_img,
                original_img_np=crop,
                output_path=output_png,
                target="logit_margin",
                details=details,
            )
            meta.update(status=details.get("status", "generated"), target_layer=layer_name,
                        target="logit_margin")
            if details.get("logits") is not None:
                probs = torch.softmax(details["logits"].float(), dim=1)
                explained = round(float(probs[0, 1]), 4)
                meta["explained_score"] = explained
                meta["score_consistent"] = abs(explained - float(spatial_result["score"])) <= 1e-3
            if details.get("heatmap") is not None:
                meta["heatmap_b64"] = "data:image/png;base64," + png_b64(heatmap_to_rgba(details["heatmap"]))
            return gradcam_b64, None, meta
        except GradCAMUnsupported as e:
            meta["status"] = "unsupported"
            return "", str(e), meta
        except Exception as e:
            print(f"Warning: Grad-CAM generation exception: {e}")
            return "", str(e), meta

    def explain_window(self, image_input, left: int, top: int) -> dict:
        """
        Grad-CAM for a user-chosen model-sized window, e.g. dragged over the image.

        The window is cut from the original pixels exactly like a scoring tile (crop, no
        resampling) and moved inside the image if it overhangs an edge. The score is the
        model's softmax P(stego) for this window only: uncalibrated, and not the image-level
        score, which is the maximum over the fixed tile grid. Nothing is written to disk.

        Raises ExplainUnavailable when no trained checkpoint is loaded, the architecture
        cannot be attributed, or the image is smaller than one window.
        """
        rgb_np, _ = self._load_rgb(image_input)
        height, width = int(rgb_np.shape[0]), int(rgb_np.shape[1])
        model, device, weights_loaded = load_spatial_model(self.spatial_model_path)
        if not weights_loaded:
            raise ExplainUnavailable(503, "No trained spatial checkpoint is loaded, so a "
                                          "heatmap would explain noise.")
        size = int(getattr(model, 'img_size', 256))
        if height < size or width < size:
            raise ExplainUnavailable(422, f"The image is {width}x{height}, smaller than one "
                                          f"{size}x{size} model window, so only the scored "
                                          "tile can be explained.")
        try:
            layer_name, target_layer = resolve_gradcam_layer(model)
        except GradCAMUnsupported as e:
            raise ExplainUnavailable(422, f"Grad-CAM is not supported for this model: {e}")

        req_left, req_top = int(left), int(top)
        left = min(max(req_left, 0), width - size)
        top = min(max(req_top, 0), height - size)
        crop = np.ascontiguousarray(rgb_np[top:top + size, left:left + size])
        if getattr(model, 'in_channels', 3) == 1:
            tensor_img = _to_tensor(np.array(Image.fromarray(crop).convert('L'), dtype=np.uint8))
        else:
            tensor_img = _to_tensor(crop)

        details = {}
        _, overlay_b64 = generate_gradcam_overlay(
            model=model, target_layer=target_layer, input_tensor=tensor_img.to(device),
            original_img_np=crop, output_path=None, target="logit_margin", details=details)
        probs = torch.softmax(details["logits"].float(), dim=1)
        return {
            "tile": {"left": left, "top": top, "width": size, "height": size},
            "requested": {"left": req_left, "top": req_top},
            "moved_inside_image": (left, top) != (req_left, req_top),
            "image_size": {"height": height, "width": width},
            "score": round(float(probs[0, 1]), 4),
            "score_kind": ("uncalibrated softmax P(stego) of this window only; the image-level "
                           "spatial score is the maximum over the fixed tile grid"),
            "status": details.get("status", "generated"),
            "method": "Grad-CAM",
            "target_layer": layer_name,
            "target": "logit_margin",
            "heatmap_b64": "data:image/png;base64," + png_b64(heatmap_to_rgba(details["heatmap"])),
            "gradcam_b64": "data:image/png;base64," + overlay_b64,
            "caveat": HEATMAP_CAVEAT,
        }

    def localize(self, image_input) -> dict:
        """
        Experimental suspicious-region map: per-tile spatial scores plus a whole-image
        Grad-CAM heatmap (app/explain/localization.py). Kept apart from `analyze`: it forms
        no verdict and changes nothing in the analysis. Nothing is written to disk.

        Raises LocalizationUnavailable: 503 without a trained checkpoint, 422 for an
        unsupported architecture or an image needing more tiles than the configured cap.
        """
        rgb_np, is_jpeg = self._load_rgb(image_input)
        model, device, weights_loaded = load_spatial_model(self.spatial_model_path)
        if not weights_loaded:
            raise LocalizationUnavailable(503, "No trained spatial checkpoint is loaded, so a "
                                               "region map would explain noise.")
        result = localize_regions(model, rgb_np, device=device)
        return localization_response(result, is_jpeg=is_jpeg)

    # --- Orchestration --------------------------------------------------------------------

    def analyze(self, image_input, request_id: str = None, jpeg_bytes: bytes = None) -> dict:
        """
        Run full multi-branch steganography detection on input image.

        Args:
            image_input: File path (str), PIL Image, or numpy uint8 ndarray.
            request_id: Optional unique request ID string for logging/heatmap saving.
            jpeg_bytes: Optional original file bytes of a JPEG input, for the display-only
                DCTR detector (a path input is read directly). Never changes the verdict.

        Returns:
            dict matching the StegoShield API contract (deployment.md §5), plus a `fusion`
            block with per-branch contributions.

        Raises:
            TypeError / ValueError for unusable input; NoValidDetectorError when every
            branch failed.
        """
        start_time = time.time()
        if request_id is None:
            request_id = f"req_{int(time.time() * 1000)}"

        rgb_np, is_jpeg = self._load_rgb(image_input)
        height, width = int(rgb_np.shape[0]), int(rgb_np.shape[1])

        # Luma for the classical branch only — those estimators are 1-D by definition.
        luma_np = np.array(Image.fromarray(rgb_np).convert('L'), dtype=np.uint8)

        classical_branch, s_class, class_reason = self._run_classical(rgb_np, luma_np)
        spatial_raw, spatial_branch, s_spatial, spatial_reason = self._run_spatial(rgb_np)
        jpeg_branch, s_jpeg, jpeg_reason = self._run_jpeg(luma_np, is_jpeg)
        payload_branch, _, payload_error = self._run_payload_structure(rgb_np, is_jpeg)

        warnings = []
        if payload_error:
            warnings.append(f"{payload_error} — the verdict was not checked for an embedded "
                            "text payload.")
        if is_jpeg and s_jpeg is None:
            warnings.append(
                "JPEG input, but no usable JPEG branch (" + jpeg_reason + ") — the JPEG "
                "branch was excluded from fusion. See the JPEG-domain note in README.md."
            )
        if s_spatial is None and spatial_branch.get("not_applicable"):
            pass  # reported by the decision policy as an input-scope reason, not a fault
        elif s_spatial is None:
            if spatial_branch.get("error"):
                warnings.append(f"Spatial branch failed and was excluded from fusion: "
                                f"{spatial_branch['error']}")
            else:
                warnings.append(
                    "No trained spatial checkpoint found — the deep branch was excluded from "
                    "fusion and its score is not a valid detection. Train one with "
                    "`python -m app.spatial_dl.train`."
                )
        if s_class is None:
            warnings.append(f"Classical branch failed and was excluded from fusion: "
                            f"{classical_branch.get('error')}")

        # The JPEG weight set applies only when the JPEG branch produced a usable score;
        # otherwise the spatial+classical set is used (unchanged from the 2026-10-07 rules).
        base_weights = FUSION_WEIGHTS_JPEG if s_jpeg is not None else FUSION_WEIGHTS
        fused = fuse_scores(
            {"classical": s_class, "spatial_dl": s_spatial, "jpeg_dl": s_jpeg},
            base_weights,
            {"classical": class_reason, "spatial_dl": spatial_reason, "jpeg_dl": jpeg_reason},
        )

        degraded = ((s_spatial is None and not spatial_branch.get("not_applicable"))
                    or s_class is None or (is_jpeg and s_jpeg is None)
                    or payload_error is not None)

        policy, policy_problem = self.current_policy()
        if policy_problem:
            warnings.append(policy_problem)
        resampling = None
        if policy.abstain_on_unsupported_input and policy.abstain_on_resampled_input:
            try:
                resampling = resampling_evidence(rgb_np)
            except Exception as e:  # an input-scope heuristic never fails the analysis
                warnings.append(f"Upscaling check failed ({e}); the input was not checked "
                                "for upscaling.")
        # Optional second models run before the decision: the robust SRNet score can feed
        # the UNCERTAIN-only secondary trigger when the policy enables it.
        jpeg_source = jpeg_bytes
        if jpeg_source is None and is_jpeg and isinstance(image_input, str):
            jpeg_source = image_input
        report_only = self._run_report_only(rgb_np, is_jpeg, warnings, jpeg_source)
        robust = report_only.get("spatial_dl_robust") or {}
        secondary = None
        if robust.get("available") and robust.get("score") is not None:
            secondary = {"score": robust["score"],
                         "model_sha256": dp.file_sha256(self._resolve(self.robust_spatial_model_path))}
        def jpeg_evidence(entry):
            entry = entry or {}
            if not (is_jpeg and entry.get("available") and entry.get("score") is not None):
                return None
            return {k: entry.get(k2) for k, k2 in (
                ("score", "score"), ("model_sha256", "model_sha256"), ("quality", "jpeg_quality"),
                ("quality_exact", "quality_exact"), ("mode", "color_mode"),
                ("width", "width"), ("height", "height"), ("sampling", "sampling"))}
        decision_inputs = dict(
            jpeg_dctr=jpeg_evidence(report_only.get("jpeg_dctr")),
            jpeg_cnn=jpeg_evidence(report_only.get("jpeg_cnn")),
            confidence=fused["confidence"],
            branch_scores={"classical": s_class, "spatial_dl": s_spatial, "jpeg_dl": s_jpeg},
            branch_reasons={"classical": class_reason, "spatial_dl": spatial_reason,
                            "jpeg_dl": jpeg_reason},
            payload={"applicable": payload_branch.get("applicable"),
                     "evidence": payload_branch.get("evidence"), "error": payload_error},
            is_jpeg=is_jpeg, image_size={"height": height, "width": width},
            resampling=resampling,
            spatial_not_applicable=spatial_branch.get("excluded_reason")
            if spatial_branch.get("not_applicable") else None,
            spatial_model_sha256=(self._spatial_checkpoint_sha256()
                                  if policy.spatial_model_sha256 and s_spatial is not None else None),
            secondary=secondary,
        )
        decision = dp.decide(policy, **decision_inputs)
        if payload_branch.get("available"):
            # The policy owns the cut; keep the branch's own flag consistent with it.
            payload_branch["evidence_threshold"] = policy.payload_evidence_threshold
            payload_branch["flagged"] = decision["payload_override"]["fired"]
        legacy = dp.decide(dp.legacy_policy(), **decision_inputs)
        decision["legacy"] = {"verdict": legacy["verdict"], "rule": legacy["rule"],
                              "thresholds": legacy["thresholds"],
                              "differs": legacy["verdict"] != decision["verdict"]}
        verdict = decision["verdict"]

        override = {"applied": False, "source": "payload_structure",
                    "rule": f"payload_structure evidence >= {policy.payload_evidence_threshold} "
                            "-> STEGO_DETECTED"}
        if decision["rule"] == "payload_override":
            without = dp.decide(dp.without_payload_rule(policy), **decision_inputs)
        if decision["rule"] == "payload_override" and without["verdict"] != "STEGO_DETECTED":
            best = payload_branch["best"]
            override.update(
                applied=True, from_verdict=without["verdict"], to_verdict=verdict,
                reason=(f"The LSB stream from pixel (0,0) decodes to text: "
                        f"{best['text_bytes']} of {best['window_bytes']} bytes are printable "
                        f"(stream {best['stream']}, starting at byte {best['start_byte']}), "
                        f"evidence {payload_branch['evidence']} >= "
                        f"{policy.payload_evidence_threshold}. The combined score "
                        f"{fused['confidence']} is unchanged; this check assumes "
                        f"{PAYLOAD_ASSUMPTION}."))

        # Grad-CAM visual explanation of the winning tile
        gradcam_b64, gradcam_error, gc_meta = self._gradcam(rgb_np, request_id, spatial_raw)
        gradcam_url = f"/explain/{request_id}.png" if gradcam_b64 else ""
        if gradcam_error and gc_meta.get("status") != "not_applicable":
            warnings.append(f"Grad-CAM unavailable: {gradcam_error}")
        if gc_meta.get("status") == "empty":
            warnings.append("Grad-CAM map is empty: no region of the scored tile raised the "
                            "model's stego score at the attributed layer.")
        if gc_meta.get("score_consistent") is False:
            warnings.append("Grad-CAM forward pass did not reproduce the reported tile score; "
                            "treat the heatmap with extra caution.")

        # Static analysis of a recovered payload. Informational only: never fused and never
        # changes the verdict; a failure is reported and the analysis continues.
        try:
            threat = threat_analysis(rgb_np, is_jpeg)
        except Exception as e:
            threat = {"applicable": True, "payload_found": None, "error": str(e)}
            warnings.append(f"Payload threat analysis failed ({e}); no payload was analysed.")

        latency_ms = int((time.time() - start_time) * 1000)
        tile = spatial_branch.get("winning_tile") if gradcam_b64 else None

        response = {
            "verdict": verdict,
            "confidence": fused["confidence"],
            "degraded": degraded,
            "verdict_override": override,
            "decision": decision,
            "branch_results": {
                "classical": classical_branch,
                "spatial_dl": spatial_branch,
                "jpeg_dl": jpeg_branch,
                "payload_structure": payload_branch,
            },
            "threat_analysis": threat,
            "report_only_models": report_only,
            "fusion_weights": fused["fusion_weights"],
            "fusion": {
                "method": "renormalised weighted mean of available branch scores",
                "formula": "confidence = sum_i(w_i * s_i), w_i = W_i / sum_{j available} W_j",
                "base_weights": dict(base_weights),
                # The decision policy's band. "uncertain" keeps its old meaning: UNCERTAIN
                # at or above it, CLEAN below it. None means that band outcome is disabled.
                "thresholds": {"stego_detected": policy.stego_threshold,
                               "uncertain": policy.clean_threshold,
                               "source": policy.thresholds_source},
                # Band verdict of `confidence` under those thresholds, before the payload
                # rule and the abstention conditions (see `decision`).
                "verdict": decision["band_verdict"],
                "components": fused["components"],
                "score_definitions": SCORE_DEFINITIONS,
                "note": ("Branch scores are on different scales (a 3-level classical vote vs. "
                         "uncalibrated network outputs); confidence is a heuristic decision "
                         "score, not a probability."),
            },
            "explanation": {
                "gradcam_url": gradcam_url,
                "gradcam_b64": f"data:image/png;base64,{gradcam_b64}" if gradcam_b64 else "",
                "tile": tile,
                "tile_original": spatial_branch.get("winning_tile_original") if gradcam_b64 else None,
                "image_size": {"height": height, "width": width},
                "method": "Grad-CAM",
                "status": gc_meta.get("status", "unavailable") if gradcam_b64 else (
                    "unavailable" if gc_meta.get("status") == "generated" else gc_meta.get("status", "unavailable")),
                "target_layer": gc_meta.get("target_layer"),
                "target": gc_meta.get("target"),
                "explained_score": gc_meta.get("explained_score"),
                "score_consistent": gc_meta.get("score_consistent"),
                "heatmap_b64": gc_meta.get("heatmap_b64", "") if gradcam_b64 else "",
                "overlay_alpha": 0.5,
                "colormap": "jet",
                "caveat": HEATMAP_CAVEAT,
            },
            "latency_ms": latency_ms,
            "disclaimer": DISCLAIMER
        }

        if warnings:
            response["warnings"] = warnings

        return response


def analyze_image_full(image_input) -> dict:
    """Convenience function running EnsembleDetector."""
    detector = EnsembleDetector()
    return detector.analyze(image_input)
