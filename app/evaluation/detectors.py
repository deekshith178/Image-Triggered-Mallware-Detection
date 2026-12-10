"""
StegoShield Detector Adapters for Unified Evaluation

Wraps each detector component (Chi-Square, RS Analysis, SPA, sequential chi-square,
prefix LSB text test, SRNet, and Ensemble)
with a consistent interface, latency profiling, error handling, and standardized outputs.
"""

import os
import sys
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, Optional, Union
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DetectorError(Exception):
    """Base exception for detector errors."""
    pass


class DetectorModelError(DetectorError):
    """Raised when detector model weights or checkpoints are missing or invalid."""
    pass


class DetectorImageError(DetectorError):
    """Raised when an image cannot be read or processed by the detector."""
    pass


class BaseDetectorAdapter(ABC):
    """Abstract base class for steganalysis detector adapters."""

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Run inference on a single image.

        Returns:
            Dict containing:
                - score: float in [0.0, 1.0] (probability or confidence of stego)
                - prediction: int (0 for clean, 1 for stego)
                - estimated_payload: Optional[float] (estimated bpp if applicable)
                - latency_ms: float (inference latency in milliseconds)
                - raw: Dict (underlying detector output)
        """
        pass


class ChiSquareDetectorAdapter(BaseDetectorAdapter):
    """Adapter for Chi-Square attack (pair-of-values)."""

    def __init__(self, p_value_threshold: float = 0.05):
        super().__init__("chi_square")
        self.p_value_threshold = p_value_threshold
        from app.classical.chi_square import analyze_chi_square
        self._analyze = analyze_chi_square

    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        try:
            with Image.open(image_path) as img:
                luma_np = np.array(img.convert("L"), dtype=np.uint8)
        except Exception as e:
            raise DetectorImageError(f"Failed to read image '{image_path}': {e}") from e

        t0 = time.perf_counter()
        res = self._analyze(luma_np)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        p_val = float(res.get("p_value", 1.0))
        flagged = bool(res.get("flagged", p_val < self.p_value_threshold))
        # Anomaly confidence: lower p-value implies higher stego probability
        score = max(0.0, min(1.0, 1.0 - p_val))

        return {
            "score": round(score, 4),
            "prediction": 1 if flagged else 0,
            "estimated_payload": res.get("estimated_payload"),
            "latency_ms": round(latency_ms, 3),
            "raw": res
        }


class RSAnalysisDetectorAdapter(BaseDetectorAdapter):
    """Adapter for RS (Regular-Singular) Analysis."""

    def __init__(self, threshold_payload: float = 0.05, multi_channel: bool = True):
        super().__init__("rs_analysis")
        self.threshold_payload = threshold_payload
        self.multi_channel = multi_channel
        from app.classical.rs_analysis import analyze_rs
        self._analyze = analyze_rs

    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        try:
            with Image.open(image_path) as img:
                rgb_img = img.convert("RGB")
                rgb_np = np.array(rgb_img, dtype=np.uint8)
                luma_np = np.array(img.convert("L"), dtype=np.uint8)
        except Exception as e:
            raise DetectorImageError(f"Failed to read image '{image_path}': {e}") from e

        t0 = time.perf_counter()
        luma_res = self._analyze(luma_np)
        best_res = luma_res

        if self.multi_channel and rgb_np.ndim == 3 and rgb_np.shape[2] >= 3:
            for c in range(3):
                ch_res = self._analyze(rgb_np[:, :, c])
                if ch_res["estimated_payload"] > best_res["estimated_payload"]:
                    best_res = ch_res

        latency_ms = (time.perf_counter() - t0) * 1000.0
        est_payload = float(best_res.get("estimated_payload", 0.0))
        flagged = est_payload >= self.threshold_payload

        # Transform payload into [0, 1] probability-like score
        score = min(1.0, max(0.0, est_payload / (self.threshold_payload * 2.0)))
        if flagged and score < 0.5:
            score = 0.5 + min(0.5, est_payload)

        return {
            "score": round(score, 4),
            "prediction": 1 if flagged else 0,
            "estimated_payload": round(est_payload, 5),
            "latency_ms": round(latency_ms, 3),
            "raw": best_res
        }


class SPADetectorAdapter(BaseDetectorAdapter):
    """Adapter for Sample Pair Analysis (SPA)."""

    def __init__(self, threshold_payload: float = 0.05):
        super().__init__("sample_pair")
        self.threshold_payload = threshold_payload
        from app.classical.sample_pair import analyze_spa
        self._analyze = analyze_spa

    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        try:
            with Image.open(image_path) as img:
                luma_np = np.array(img.convert("L"), dtype=np.uint8)
        except Exception as e:
            raise DetectorImageError(f"Failed to read image '{image_path}': {e}") from e

        t0 = time.perf_counter()
        res = self._analyze(luma_np)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        est_payload = float(res.get("estimated_payload", 0.0))
        flagged = est_payload >= self.threshold_payload
        score = min(1.0, max(0.0, est_payload / (self.threshold_payload * 2.0)))
        if flagged and score < 0.5:
            score = 0.5 + min(0.5, est_payload)

        return {
            "score": round(score, 4),
            "prediction": 1 if flagged else 0,
            "estimated_payload": round(est_payload, 5),
            "latency_ms": round(latency_ms, 3),
            "raw": res
        }


class SequentialChiSquareDetectorAdapter(BaseDetectorAdapter):
    """Adapter for Westfeld's sequential pair-of-values chi-square over raster-order prefixes."""

    def __init__(self, alpha: float = 0.05):
        super().__init__("sequential_chi_square")
        self.alpha = alpha
        from app.classical.sequential_lsb import analyze_sequential_chi_square
        self._analyze = analyze_sequential_chi_square

    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        try:
            with Image.open(image_path) as img:
                rgb_np = np.array(img.convert("RGB"), dtype=np.uint8)
        except Exception as e:
            raise DetectorImageError(f"Failed to read image '{image_path}': {e}") from e

        t0 = time.perf_counter()
        res = self._analyze(rgb_np, alpha=self.alpha)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Drop the per-prefix curves; keep the per-stream summary.
        raw = dict(res)
        raw["streams"] = {
            k: {kk: vv for kk, vv in v.items() if kk not in ("prefix_grid", "p_values", "dfs")}
            for k, v in res["streams"].items()
        }
        return {
            "score": round(float(res["score"]), 4),
            "prediction": 1 if res["flagged"] else 0,
            "estimated_payload": round(float(res["estimated_payload"]), 6),
            "latency_ms": round(latency_ms, 3),
            "raw": raw
        }


class PrefixLSBTextDetectorAdapter(BaseDetectorAdapter):
    """
    Adapter for the order-aware leading-LSB-stream text test.

    Uses knowledge of the embedding order (sequential LSB replacement from pixel (0, 0))
    and of the payload type (text); it is not a general steganalysis method.
    """

    def __init__(self, max_pixels: int = 32768, evidence_half: float = 5.0):
        super().__init__("prefix_lsb_text")
        self.max_pixels = max_pixels
        self.evidence_half = evidence_half
        from app.classical.sequential_lsb import analyze_prefix_lsb_text
        self._analyze = analyze_prefix_lsb_text

    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        try:
            with Image.open(image_path) as img:
                rgb_np = np.array(img.convert("RGB"), dtype=np.uint8)
        except Exception as e:
            raise DetectorImageError(f"Failed to read image '{image_path}': {e}") from e

        t0 = time.perf_counter()
        res = self._analyze(rgb_np, max_pixels=self.max_pixels, evidence_half=self.evidence_half)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "score": round(float(res["score"]), 4),
            "prediction": 1 if res["flagged"] else 0,
            "estimated_payload": None,
            "latency_ms": round(latency_ms, 3),
            "raw": res
        }


class SRNetDetectorAdapter(BaseDetectorAdapter):
    """Adapter for Spatial Deep Learning SRNet detector."""

    def __init__(
        self,
        model_path: Union[str, Path] = "models/spatial_srnet.pt",
        tiled: bool = True,
        threshold: float = 0.5,
        project_root: Path = PROJECT_ROOT,
    ):
        super().__init__("srnet")
        self.model_path = Path(model_path)
        if not self.model_path.is_absolute():
            self.model_path = (project_root / self.model_path).resolve()

        if not self.model_path.is_file():
            raise DetectorModelError(
                f"SRNet checkpoint file '{self.model_path}' not found. "
                f"Please ensure trained weights are placed in models/."
            )

        self.tiled = tiled
        self.threshold = threshold

        from app.spatial_dl.predict import load_spatial_model, predict_spatial_dl
        # Eagerly load model to verify weights and fail early if corrupt
        try:
            self.model, self.device, weights_loaded = load_spatial_model(
                str(self.model_path), require_weights=True
            )
            if not weights_loaded:
                raise DetectorModelError(f"SRNet model at '{self.model_path}' failed to load trained weights.")
        except Exception as e:
            raise DetectorModelError(f"Failed to load SRNet model from '{self.model_path}': {e}") from e

        self._predict_fn = predict_spatial_dl

    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        try:
            with Image.open(image_path) as img:
                rgb_np = np.array(img.convert("RGB"), dtype=np.uint8)
        except Exception as e:
            raise DetectorImageError(f"Failed to read image '{image_path}': {e}") from e

        t0 = time.perf_counter()
        res = self._predict_fn(
            rgb_np,
            model_path=str(self.model_path),
            tiled=self.tiled,
            threshold=self.threshold
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        score = float(res.get("score", 0.0))
        flagged = bool(res.get("flagged", score > self.threshold))

        return {
            "score": round(score, 4),
            "prediction": 1 if flagged else 0,
            "estimated_payload": None,
            "latency_ms": round(latency_ms, 3),
            "raw": res
        }


class EnsembleDetectorAdapter(BaseDetectorAdapter):
    """Adapter for multi-branch Ensemble Detector."""

    def __init__(
        self,
        spatial_model_path: Union[str, Path] = "models/spatial_srnet.pt",
        require_spatial: bool = True,
        project_root: Path = PROJECT_ROOT,
    ):
        super().__init__("ensemble")
        self.spatial_model_path = Path(spatial_model_path)
        if not self.spatial_model_path.is_absolute():
            self.spatial_model_path = (project_root / self.spatial_model_path).resolve()

        if require_spatial and not self.spatial_model_path.is_file():
            raise DetectorModelError(
                f"Ensemble requires spatial SRNet checkpoint '{self.spatial_model_path}', which does not exist."
            )

        from app.ensemble.fusion import EnsembleDetector
        self.detector = EnsembleDetector(spatial_model_path=str(self.spatial_model_path))

    def predict(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        try:
            res = self.detector.analyze(str(image_path))
        except Exception as e:
            raise DetectorImageError(f"Ensemble failed on '{image_path}': {e}") from e
        latency_ms = (time.perf_counter() - t0) * 1000.0

        verdict = res.get("verdict", "CLEAN")
        conf = float(res.get("confidence", 0.0))
        prediction = 1 if verdict == "STEGO_DETECTED" else 0

        # Estimated payload from classical branch if present
        est_payload = None
        cl_branch = res.get("branch_results", {}).get("classical", {})
        if "estimated_payload" in cl_branch:
            est_payload = float(cl_branch["estimated_payload"])

        return {
            "score": round(conf, 4),
            "prediction": prediction,
            "estimated_payload": est_payload,
            "latency_ms": round(latency_ms, 3),
            "raw": res
        }


AVAILABLE_DETECTORS = {
    "chi_square": ChiSquareDetectorAdapter,
    "rs_analysis": RSAnalysisDetectorAdapter,
    "sample_pair": SPADetectorAdapter,
    "sequential_chi_square": SequentialChiSquareDetectorAdapter,
    "prefix_lsb_text": PrefixLSBTextDetectorAdapter,
    "srnet": SRNetDetectorAdapter,
    "ensemble": EnsembleDetectorAdapter,
}


def get_detector(name: str, **kwargs) -> BaseDetectorAdapter:
    """
    Factory function to instantiate a detector adapter by name.
    """
    name_clean = name.lower().strip()
    if name_clean not in AVAILABLE_DETECTORS:
        raise ValueError(
            f"Unknown detector '{name}'. Available detectors: {list(AVAILABLE_DETECTORS.keys())}"
        )
    return AVAILABLE_DETECTORS[name_clean](**kwargs)
