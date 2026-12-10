"""
Display-only JPEG detector: DCTR features (app/jpeg_dl/dctr.py) + L2 logistic regression,
trained on the NINJA JPEG dataset by tools/train_jpeg_dctr.py.

The model file (default models/jpeg_dctr.npz, `STEGOSHIELD_JPEG_DCTR_MODEL`) holds plain
arrays and a JSON metadata string; it is read with ``allow_pickle=False``. Layout:

* ``meta``: JSON (mode "global" or "per_qf", qualities, threshold, validation and test
  summary, feature settings, training provenance). Optional ``thresholds``: one threshold per
  parameter group (e.g. {"75": .., "90": .., "95": ..}); a group without one uses ``threshold``.
* ``keep``: indices of the features used (constant-in-training features dropped).
* ``mean_<g>``, ``scale_<g>``, ``coef_<g>``, ``intercept_<g>`` for each group g: "all" in
  global mode, the training qualities ("70", "80", "90") in per-QF mode.

The score is P(stego) from the logistic model under the training class mix (1 cover : 3
stego); it is not calibrated for other priors. The threshold was fixed on validation data
(minimum P_E) before the test run. This module never contributes to the fused verdict.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np

from app.jpeg_dl import dctr

FORMAT = 1
_CACHE: Dict[Tuple[str, float], "DctrModel"] = {}


class DctrModel:
    def __init__(self, arrays: Dict[str, np.ndarray], sha256: Optional[str] = None):
        self.meta = json.loads(str(arrays["meta"]))
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"unsupported DCTR model format {self.meta.get('format')!r}")
        self.keep = np.asarray(arrays["keep"], dtype=np.int64)
        self.groups = list(self.meta["groups"])
        self.params = {g: (np.asarray(arrays[f"mean_{g}"], np.float64), np.asarray(arrays[f"scale_{g}"], np.float64),
                           np.asarray(arrays[f"coef_{g}"], np.float64), float(arrays[f"intercept_{g}"]))
                       for g in self.groups}
        for g, (m, s, c, _) in self.params.items():
            if not (m.shape == s.shape == c.shape == self.keep.shape):
                raise ValueError(f"DCTR model group {g}: array shapes do not match")
        self.threshold = float(self.meta["threshold"])
        self.thresholds = {str(g): float(t) for g, t in (self.meta.get("thresholds") or {}).items()}
        unknown = set(self.thresholds) - set(self.groups)
        if unknown:
            raise ValueError(f"DCTR model thresholds for unknown groups {sorted(unknown)}")
        self.sha256 = sha256

    @property
    def mode(self) -> str:
        return self.meta["mode"]

    def group_for(self, quality: int) -> Tuple[str, bool]:
        """Parameter group for a JPEG quality and whether that quality was trained on."""
        trained = [int(q) for q in self.meta["qualities"]]
        in_range = quality in trained
        if self.mode == "global":
            return "all", in_range
        nearest = min(trained, key=lambda q: (abs(q - quality), q))
        return str(nearest), in_range

    def threshold_for(self, quality: int) -> float:
        """The validation threshold of the parameter group used for this quality."""
        return self.thresholds.get(self.group_for(quality)[0], self.threshold)

    def score_features(self, features: np.ndarray, quality: int) -> float:
        group, _ = self.group_for(quality)
        mean, scale, coef, intercept = self.params[group]
        x = (np.asarray(features, np.float64)[self.keep] - mean) / scale
        z = float(x @ coef + intercept)
        return float(1.0 / (1.0 + np.exp(-np.clip(z, -60, 60))))


def save_model(path, meta: Dict, keep: np.ndarray, params: Dict[str, Tuple]) -> None:
    arrays = {"meta": np.array(json.dumps(dict(meta, format=FORMAT, groups=list(params)))),
              "keep": np.asarray(keep, np.int32)}
    for g, (mean, scale, coef, intercept) in params.items():
        arrays.update({f"mean_{g}": np.asarray(mean, np.float32), f"scale_{g}": np.asarray(scale, np.float32),
                       f"coef_{g}": np.asarray(coef, np.float32), f"intercept_{g}": np.float64(intercept)})
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f, **arrays)


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(path) -> DctrModel:
    """Load (cached by path and modification time) without unpickling."""
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key not in _CACHE:
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        _CACHE.clear()
        _CACHE[key] = DctrModel(arrays, sha256=_sha256(path))
    return _CACHE[key]


def predict_dctr(source, model_path) -> Dict:
    """Score one JPEG (bytes or path). Raises ValueError for unusable input."""
    model = load_model(model_path)
    features, facts = dctr.dctr_features(source, max_side=model.meta["feature"]["max_side"])
    quality = facts["quality"]
    score = model.score_features(features, quality)
    group, in_range = model.group_for(quality)
    notes = []
    if not facts["quality_exact"]:
        notes.append(f"quantisation tables are not the standard IJG tables; quality estimated as {quality}")
    if not in_range:
        notes.append(f"JPEG quality {quality} was not in training (trained on "
                     f"{', '.join(str(q) for q in model.meta['qualities'])}); the score is unvalidated")
    return {
        "model": "DCTR + logistic regression",
        "score": round(score, 4),
        "threshold": round(model.threshold_for(quality), 4),
        "flagged_at_validation_threshold": bool(score >= model.threshold_for(quality)),
        "color_mode": facts["mode"],
        "width": facts["width"],
        "height": facts["height"],
        "sampling": facts.get("sampling"),
        "jpeg_quality": quality,
        "quality_exact": facts["quality_exact"],
        "quality_in_training_range": in_range,
        "parameter_group": group,
        "crop": facts["crop"],
        "model_sha256": model.sha256,
        "trained_on": model.meta.get("dataset"),
        "embedding_methods": model.meta.get("embedding_methods"),
        "test_summary": model.meta.get("test_summary"),
        "notes": notes,
    }
