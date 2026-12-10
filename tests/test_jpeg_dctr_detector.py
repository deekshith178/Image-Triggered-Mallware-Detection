"""
Display-only DCTR JPEG detector: model file round trip (no pickle), scoring, the
report-only entry in EnsembleDetector.analyze and /analyze, and verdict invariance.
Uses small synthetic model files, so no trained model is needed.
"""

import io
import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main, reports
from app.ensemble import fusion
from app.ensemble.fusion import EnsembleDetector
from app.jpeg_dl import dctr
from app.jpeg_dl import dctr_detector as det

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN2 = os.path.join(PROJECT_ROOT, "models", "spatial_srnet.pt")


def textured(h=256, w=256, seed=0):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = 120 + 50 * np.sin(x / 7.0) * np.cos(y / 11.0) + rng.normal(0, 6, (h, w))
    return np.clip(np.stack([base, base * 0.95, base * 1.05], -1), 0, 255).astype(np.uint8)


def jpeg(arr, quality=80):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def fake_model(path, mode="global", coef_value=0.0, intercept=0.5, threshold=0.6):
    keep = np.arange(dctr.FEATURE_DIM)
    groups = ["all"] if mode == "global" else ["70", "80", "90"]
    params = {g: (np.zeros(keep.size), np.ones(keep.size), np.full(keep.size, coef_value), intercept + i)
              for i, g in enumerate(groups)}
    det.save_model(path, {"mode": mode, "C": 0.01, "threshold": threshold, "qualities": [70, 80, 90],
                          "feature": {"max_side": dctr.DEFAULT_MAX_SIDE}, "dataset": "synthetic",
                          "embedding_methods": ["JMIPOD", "JUNIWARD", "UERD"],
                          "test_summary": {"auc": 0.5}}, keep, params)
    return path


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def test_model_round_trip_and_scores(tmp_path):
    model = det.load_model(fake_model(tmp_path / "m.npz", intercept=0.25))
    assert model.mode == "global" and model.threshold == 0.6 and len(model.sha256) == 64
    assert model.score_features(np.zeros(8000), 80) == pytest.approx(sigmoid(0.25))
    assert model.group_for(80) == ("all", True) and model.group_for(75) == ("all", False)


def test_per_quality_model_uses_the_nearest_trained_quality(tmp_path):
    model = det.load_model(fake_model(tmp_path / "q.npz", mode="per_qf", intercept=0.0))
    assert model.group_for(90) == ("90", True)
    assert model.group_for(75) == ("70", False)       # tie 70/80 goes to the lower quality
    assert model.group_for(95) == ("90", False)
    assert model.score_features(np.zeros(8000), 80) == pytest.approx(sigmoid(1.0))


def test_model_file_is_read_without_pickle(tmp_path):
    bad = tmp_path / "pickled.npz"
    np.savez(bad, meta=np.array([{"evil": 1}], dtype=object), keep=np.arange(3))
    with pytest.raises(ValueError):
        det.load_model(bad)


def test_unknown_format_and_mismatched_shapes_are_rejected(tmp_path):
    path = fake_model(tmp_path / "m.npz")
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))
    with pytest.raises(ValueError, match="format"):
        det.DctrModel(dict(arrays, meta=np.array(json.dumps(dict(meta, format=99)))))
    with pytest.raises(ValueError, match="shapes"):
        det.DctrModel(dict(arrays, coef_all=np.zeros(5)))


def test_predict_dctr_fields_and_quality_notes(tmp_path):
    path = fake_model(tmp_path / "m.npz", intercept=1.0, threshold=0.5)
    res = det.predict_dctr(jpeg(textured(), 80), path)
    assert res["score"] == pytest.approx(sigmoid(1.0), abs=1e-4)
    assert res["flagged_at_validation_threshold"] is True
    assert res["jpeg_quality"] == 80 and res["quality_in_training_range"] and res["notes"] == []
    assert res["crop"] == {"top": 0, "left": 0, "height": 256, "width": 256}
    odd = det.predict_dctr(jpeg(textured(), 75), path)
    assert not odd["quality_in_training_range"] and "not in training" in odd["notes"][0]


# --- EnsembleDetector report-only entry --------------------------------------------------

def test_report_only_entry_states(tmp_path):
    model = str(fake_model(tmp_path / "m.npz"))
    rgb = textured()
    on = EnsembleDetector(jpeg_dctr_model_path=model)
    assert on._run_report_only(rgb, False, [])["jpeg_dctr"]["reason"].startswith("not applicable")
    assert "not provided" in on._run_report_only(rgb, True, [])["jpeg_dctr"]["reason"]
    got = on._run_report_only(rgb, True, [], jpeg(rgb))["jpeg_dctr"]
    assert got["available"] and got["installed"] and "report-only" in got["role"]
    missing = EnsembleDetector(jpeg_dctr_model_path=str(tmp_path / "absent.npz"))
    assert missing._run_report_only(rgb, True, [], jpeg(rgb))["jpeg_dctr"]["installed"] is False
    assert "jpeg_dctr" not in EnsembleDetector()._run_report_only(rgb, True, [], jpeg(rgb))


def test_unusable_jpeg_is_a_reason_and_a_crash_is_a_warning(tmp_path, monkeypatch):
    model = str(fake_model(tmp_path / "m.npz"))
    on = EnsembleDetector(jpeg_dctr_model_path=model)
    tiny = on._run_report_only(textured(12, 12), True, [], jpeg(textured(12, 12)))["jpeg_dctr"]
    assert tiny["available"] is False and "too small" in tiny["reason"]
    monkeypatch.setattr(fusion, "predict_dctr", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    warnings = []
    out = on._run_report_only(textured(), True, warnings, jpeg(textured()))["jpeg_dctr"]
    assert out["error"] == "boom" and any("DCTR" in w for w in warnings)


@pytest.mark.skipif(not os.path.isfile(RUN2), reason="run2 checkpoint not present")
def test_dctr_never_changes_the_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    data = jpeg(textured(), 80)
    path = tmp_path / "x.jpg"
    path.write_bytes(data)
    base = EnsembleDetector(spatial_model_path=RUN2).analyze(str(path), "dctr_base")
    extra = EnsembleDetector(spatial_model_path=RUN2,
                             jpeg_dctr_model_path=str(fake_model(tmp_path / "m.npz", intercept=5.0))
                             ).analyze(str(path), "dctr_extra")
    entry = extra["report_only_models"]["jpeg_dctr"]
    assert entry["available"] and entry["flagged_at_validation_threshold"]
    for key in ("verdict", "confidence", "fusion_weights"):
        assert extra[key] == base[key]
    assert extra["decision"]["verdict"] == base["decision"]["verdict"]
    assert {c["branch"] for c in extra["fusion"]["components"]} == {"classical", "spatial_dl", "jpeg_dl"}


# --- API ---------------------------------------------------------------------------------

def test_analyze_endpoint_reports_dctr_for_jpeg_uploads(tmp_path, monkeypatch):
    monkeypatch.setattr(main.detector, "jpeg_dctr_model_path", str(fake_model(tmp_path / "m.npz")))
    client = TestClient(main.app)
    r = client.post("/analyze", files={"file": ("photo.jpg", jpeg(textured(), 90), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    entry = body["report_only_models"]["jpeg_dctr"]
    assert entry["available"] is True and entry["jpeg_quality"] == 90
    assert body["verdict"] == "UNCERTAIN"                     # JPEG stays out of scope
    inventory = reports.model_inventory(main.detector)
    dctr_row = next(m for m in inventory if m["branch"] == "jpeg_dctr")
    assert dctr_row["checkpoint"]["present"] and dctr_row["checkpoint"]["threshold"] == 0.6
    buf = io.BytesIO()
    Image.fromarray(textured()).save(buf, format="PNG")
    png = client.post("/analyze", files={"file": ("p.png", buf.getvalue(), "image/png")}).json()
    assert png["report_only_models"]["jpeg_dctr"]["reason"].startswith("not applicable")


def test_per_quality_thresholds(tmp_path):
    path = fake_model(tmp_path / "q.npz", mode="per_qf", threshold=0.6)
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(str(arrays["meta"]))
    keep = arrays["keep"]
    params = {g: (arrays[f"mean_{g}"], arrays[f"scale_{g}"], arrays[f"coef_{g}"], float(arrays[f"intercept_{g}"]))
              for g in meta["groups"]}
    meta.pop("format"); meta.pop("groups")
    det.save_model(tmp_path / "t.npz", dict(meta, thresholds={"70": 0.3, "90": 0.8}), keep, params)
    model = det.load_model(tmp_path / "t.npz")
    assert model.threshold_for(70) == 0.3 and model.threshold_for(90) == 0.8
    assert model.threshold_for(80) == 0.6 and model.threshold_for(95) == 0.8     # no own threshold / nearest group
    res = det.predict_dctr(jpeg(textured(), 90), str(tmp_path / "t.npz"))
    assert res["threshold"] == 0.8 and res["parameter_group"] == "90"
    det.save_model(tmp_path / "bad.npz", dict(meta, thresholds={"60": 0.5}), keep, params)
    with pytest.raises(ValueError, match="unknown groups"):
        det.load_model(tmp_path / "bad.npz")
