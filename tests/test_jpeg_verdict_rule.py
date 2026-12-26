"""
Policy "abstain-v4": a JPEG inside the validated DCTR scope (grayscale, standard quality 75,
512 x 512, the fitted model) is decided by the DCTR score; any other JPEG stays UNCERTAIN.
The shipped policy disables both JPEG thresholds and requires review for every JPEG.
Covers the policy fields, decide(), analyze() wiring, the shipped file and the dashboard meter.
"""

import io
import os

import numpy as np
import pytest
from PIL import Image

from app.ensemble import decision_policy as dp
from app.ensemble import fusion
from app.ensemble.fusion import EnsembleDetector
from tests.test_dashboard_view import needs_node, run_view
from tests.test_jpeg_dctr_detector import fake_model

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SHIPPED = os.path.join(PROJECT_ROOT, "models", "decision_policy.json")
SCOPE = {"mode": "L", "quality": 75, "width": 512, "height": 512}
V4 = dp.DecisionPolicy(name="v4-test", stego_threshold=0.49, clean_threshold=0.49, band_decides_stego=False,
                       jpeg_stego_threshold=0.9, jpeg_clean_threshold=0.2, jpeg_model_sha256="a" * 64,
                       jpeg_scope=SCOPE)
V4_CLEAN_ONLY = dp.with_overrides(V4, jpeg_decides_stego=False)
V3 = dp.DecisionPolicy(name="v3-test", stego_threshold=0.49, clean_threshold=0.49, band_decides_stego=False)


def dctr(score=0.99, **kw):
    d = {"score": score, "model_sha256": "a" * 64, "quality": 75, "quality_exact": True,
         "mode": "L", "width": 512, "height": 512}
    d.update(kw)
    return d


def run(policy, jpeg_dctr, is_jpeg=True):
    return dp.decide(policy, confidence=0.3, branch_scores={"classical": 0.0, "spatial_dl": 0.1, "jpeg_dl": None},
                     branch_reasons={"jpeg_dl": "no checkpoint"},
                     payload={"applicable": not is_jpeg, "evidence": 0.0, "error": None},
                     is_jpeg=is_jpeg, image_size={"height": 512, "width": 512}, jpeg_dctr=jpeg_dctr)


def test_fields_default_off_and_old_files_load_unchanged():
    p = dp.DecisionPolicy()
    assert p.jpeg_stego_threshold is None and p.jpeg_clean_threshold is None and p.jpeg_scope == {}
    old = dp.DecisionPolicy.from_dict({"name": "old", "stego_threshold": 0.5, "clean_threshold": 0.5})
    assert old.jpeg_stego_threshold is None
    assert dp.DecisionPolicy.from_dict(V4.to_dict()) == V4


@pytest.mark.parametrize("kw, match", [
    ({"jpeg_stego_threshold": 0.9}, "set together"),
    ({"jpeg_stego_threshold": 0.2, "jpeg_clean_threshold": 0.9, "jpeg_scope": SCOPE}, "must not exceed"),
    ({"jpeg_stego_threshold": 1.5, "jpeg_clean_threshold": 0.2, "jpeg_scope": SCOPE}, "finite numbers"),
    ({"jpeg_stego_threshold": 0.9, "jpeg_clean_threshold": 0.2}, "jpeg_scope"),
])
def test_invalid_jpeg_rule_is_rejected(kw, match):
    with pytest.raises(ValueError, match=match):
        dp.DecisionPolicy(**kw)


@pytest.mark.parametrize("score, verdict, rule", [
    (0.95, dp.STEGO, "jpeg_dctr"), (0.9, dp.STEGO, "jpeg_dctr"),          # at the line -> STEGO
    (0.5, dp.UNCERTAIN, "score_band"), (0.2, dp.UNCERTAIN, "score_band"),  # CLEAN needs < 0.2
    (0.1999, dp.CLEAN, "jpeg_dctr"), (0.0, dp.CLEAN, "jpeg_dctr"),
])
def test_in_scope_jpeg_is_decided_by_the_dctr_score(score, verdict, rule):
    d = run(V4, dctr(score))
    assert d["verdict"] == verdict and d["rule"] == rule and d["score"] == score
    assert d["jpeg_rule"]["applied"] is True and d["thresholds"]["stego_detected"] == 0.9
    assert d["thresholds"]["clean_below"] == 0.2 and d["payload_override"]["fired"] is False
    if verdict == dp.UNCERTAIN:
        assert d["uncertainty_reasons"] == [dp.BORDERLINE_SCORE]
    else:
        assert d["uncertainty_reasons"] == [] and d["reasons"][0]["code"] == dp.JPEG_DETECTOR_ONLY
        assert d["reasons"][0]["blocking"] is False


@pytest.mark.parametrize("score, verdict, rule", [
    (0.99, dp.UNCERTAIN, "abstain"), (0.9, dp.UNCERTAIN, "abstain"),
    (0.5, dp.UNCERTAIN, "score_band"), (0.1, dp.CLEAN, "jpeg_dctr"),
])
def test_clean_only_rule_never_reports_stego(score, verdict, rule):
    d = run(V4_CLEAN_ONLY, dctr(score))
    assert d["verdict"] == verdict and d["rule"] == rule and d["band_decides_stego"] is False
    assert d["jpeg_rule"]["decides_stego"] is False
    if score >= 0.9:
        assert d["band_verdict"] == dp.STEGO and d["uncertainty_reasons"] == [dp.BAND_ONLY_EVIDENCE]
        reason = d["reasons"][0]
        assert reason["blocks"] == [dp.STEGO] and reason["branch"] == "jpeg_dctr" and "1 in 10" in reason["message"]


def test_non_boolean_jpeg_decides_stego_is_rejected():
    with pytest.raises(ValueError, match="jpeg_decides_stego"):
        dp.DecisionPolicy(jpeg_decides_stego="false")


@pytest.mark.parametrize("kw, text", [
    ({"mode": "RGB"}, "colour mode"),
    ({"quality": 80}, "quality 80"),
    ({"quality_exact": False}, "non-standard"),
    ({"width": 1024}, "width 1024"),
    ({"height": 256}, "height 256"),
    ({"model_sha256": "b" * 64}, "not the one"),
    ({"score": None}, "no DCTR score"),
    ({"score": float("nan")}, "no DCTR score"),
])
def test_out_of_scope_jpeg_stays_uncertain_with_the_reason(kw, text):
    d = run(V4, dctr(**kw))
    assert d["verdict"] == dp.UNCERTAIN and d["rule"] == "abstain"
    assert d["jpeg_rule"]["applied"] is False and any(text in p for p in d["jpeg_rule"]["problems"])
    reason = next(r for r in d["reasons"] if r["code"] == dp.UNSUPPORTED_INPUT)
    assert reason["blocking"] and text in reason["message"]


def test_missing_dctr_entry_and_v3_policy_keep_jpegs_uncertain():
    assert run(V4, None)["verdict"] == dp.UNCERTAIN
    d = run(V3, dctr(0.99))
    assert d["verdict"] == dp.UNCERTAIN and d["jpeg_rule"] == {"enabled": False, "applied": False, "problems": []}


def test_png_is_not_affected_by_the_jpeg_rule():
    a, b = run(V4, dctr(0.99), is_jpeg=False), run(V3, None, is_jpeg=False)
    assert a["verdict"] == b["verdict"] == dp.CLEAN and a["jpeg_rule"]["applied"] is False


def _gray_jpeg(path, size=512, quality=75, mode="L"):
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:size, 0:size]
    base = np.clip(120 + 50 * np.sin(x / 7.0) * np.cos(y / 11.0) + rng.normal(0, 6, (size, size)), 0, 255)
    img = Image.fromarray(base.astype(np.uint8), "L")
    (img if mode == "L" else img.convert("RGB")).save(path, format="JPEG", quality=quality)
    return str(path)


@pytest.mark.parametrize("intercept, clean_only, verdict, rule", [
    (5.0, False, dp.STEGO, "jpeg_dctr"), (-5.0, False, dp.CLEAN, "jpeg_dctr"),
    (5.0, True, dp.UNCERTAIN, "abstain"), (-5.0, True, dp.CLEAN, "jpeg_dctr")])
def test_analyze_passes_the_dctr_score_into_the_decision(tmp_path, monkeypatch, intercept, clean_only,
                                                         verdict, rule):
    monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    model = str(fake_model(tmp_path / "m.npz", intercept=intercept))
    from app.jpeg_dl.dctr_detector import load_model
    policy = dp.with_overrides(V4, jpeg_model_sha256=load_model(model).sha256,
                               jpeg_decides_stego=not clean_only)
    detector = EnsembleDetector(jpeg_dctr_model_path=model, decision_policy=policy)
    out = detector.analyze(_gray_jpeg(tmp_path / "g.jpg"), f"jpeg_rule_{intercept}_{clean_only}")
    assert out["verdict"] == verdict and out["decision"]["rule"] == rule
    assert out["decision"]["score"] == out["report_only_models"]["jpeg_dctr"]["score"]
    colour = detector.analyze(_gray_jpeg(tmp_path / "c.jpg", mode="RGB"), "jpeg_rule_rgb")
    assert colour["verdict"] == dp.UNCERTAIN and colour["decision"]["jpeg_rule"]["problems"]


def test_shipped_policy_requires_review_for_every_jpeg():
    policy, problem = dp.load_policy(SHIPPED)
    assert problem is None and policy.name.startswith("abstain-v4")
    assert policy.band_decides_stego is False and policy.stego_threshold == 0.4913   # v3 pixel rules kept
    assert policy.jpeg_decides_stego is False
    assert policy.jpeg_scope == SCOPE and len(policy.jpeg_model_sha256) == 64
    assert policy.jpeg_clean_threshold is None and policy.jpeg_stego_threshold is None
    v = policy.jpeg_validation
    assert v["alpha"] == 0.01 and v["beta"] == 0.10 and v["test_once"]["clean"]["n"] == 2700
    assert v["test_once"]["stego"]["n"] == 8100 and v["val_in_sample"]["n_stego"] == 8109
    assert v["independent_clean"]["all"]["n"] == 1200
    for score in (0.0, 0.2735, 0.5, 1.0):
        decision = run(policy, dctr(score, model_sha256=policy.jpeg_model_sha256))
        assert decision["verdict"] == dp.UNCERTAIN
        assert not decision["jpeg_rule"]["enabled"]
        assert any(r["code"] == dp.UNSUPPORTED_INPUT for r in decision["reasons"])


def test_shipped_policy_never_clears_when_spatial_model_missing():
    policy, problem = dp.load_policy(SHIPPED)
    assert problem is None
    decision = dp.decide(policy, confidence=0.01, branch_scores={"classical": 0.01},
                         payload={"evidence": 0.0}, image_size={"height": 512, "width": 512})
    assert decision["verdict"] == dp.UNCERTAIN
    assert any(r["code"] == dp.DETECTOR_UNAVAILABLE for r in decision["reasons"])


@pytest.mark.requires_dataset
@pytest.mark.parametrize("method", ["JUNIWARD", "UERD"])
def test_previously_cleared_jpegs_require_review(method):
    from pathlib import Path
    from fastapi.testclient import TestClient
    from app.main import app
    path = Path(PROJECT_ROOT, "data/raw/alaska_qf75_gray512/stego", method, "41593.jpg")
    if not path.is_file():
        pytest.skip("ALASKA regression sample unavailable")
    response = TestClient(app).post("/analyze", files={"file": (path.name, path.read_bytes(), "image/jpeg")})
    assert response.status_code == 200
    assert response.json()["verdict"] == dp.UNCERTAIN


def test_fit_rule_bounds_false_alarms_and_the_worst_method():
    from tools import fit_jpeg_verdict as tool
    rng = np.random.default_rng(0)
    rows = [{"label": "0", "method": "cover", "score": s, "group": f"g{i}"}
            for i, s in enumerate(rng.uniform(0, 0.8, 999))]
    shift = {"JUNIWARD": 0.3, "UERD": 0.4, "nsF5": 0.6}
    for m, lo in shift.items():
        rows += [{"label": "1", "method": m, "score": s, "group": f"g{i}"}
                 for i, s in enumerate(rng.uniform(lo, 1.0, 999))]
    fit = tool.fit(rows)
    clean = np.array([r["score"] for r in rows if r["label"] == "0"])
    assert (1 + np.sum(clean >= fit["stego_threshold"])) / 1000 <= tool.ALPHA
    assert (1 + np.sum(clean >= fit["stego_threshold"] - 1e-3)) / 1000 > tool.ALPHA  # smallest such t
    for m in shift:
        s = np.array([r["score"] for r in rows if r["method"] == m])
        assert (1 + np.sum(s < fit["clean_threshold"])) / 1000 <= tool.BETA
    assert fit["clean_threshold"] == min(fit["clean_threshold_by_method"].values())   # JUNIWARD decides
    ev = tool.evaluate(rows, fit["stego_threshold"], fit["clean_threshold"])
    assert ev["clean"]["n"] == 999 and sum(ev["stego"][k] for k in ("STEGO", "CLEAN", "UNCERTAIN")) == 2997


@needs_node
def test_dashboard_meter_for_a_decided_jpeg():
    out = run_view("""
      const dec = v => ({rule: "jpeg_dctr", score: 0.97, thresholds: {stego_detected: 0.9, clean_below: 0.2},
                         jpeg_rule: {enabled: true, applied: true}, reasons: []});
      const j = {applicable: true};
      return {
        stego: V.decisiveView({verdict: "STEGO_DETECTED", confidence: 0.2, branch_results: {jpeg_dl: j}, decision: dec()}),
        cleanOnly: V.decisiveView({verdict: "UNCERTAIN", confidence: 0.2, branch_results: {jpeg_dl: j},
          decision: {...dec(), rule: "abstain", jpeg_rule: {enabled: true, applied: true, decides_stego: false}}}),
        cleanView: V.decisionView({verdict: "CLEAN", decision: {...dec(), band_decides_stego: false, jpeg_rule: {applied: true},
          validation: {val_in_sample: {n_clean: 2703, n_stego: 8109, stego_miss_rate: 0.0638}}}}),
        scope: V.decisiveView({verdict: "UNCERTAIN", confidence: 0.2, branch_results: {jpeg_dl: j},
          report_only_models: {jpeg_dctr: {available: true, score: 0.4, threshold: 0.53, quality_in_training_range: true, jpeg_quality: 75}},
          decision: {rule: "abstain", reasons: [], thresholds: {}, jpeg_rule: {enabled: true, applied: false}}}),
        unsupported: V.decisiveView({verdict: "UNCERTAIN", confidence: 0.2, branch_results: {jpeg_dl: j},
          report_only_models: {jpeg_dctr: {available: true, score: 0.4, threshold: 0.53, quality_in_training_range: false, jpeg_quality: 90}},
          decision: {rule: "abstain", reasons: [], thresholds: {}, jpeg_rule: {enabled: true, applied: false}}}),
      };
    """)
    assert out["stego"]["kind"] == "jpeg" and out["stego"]["value"] == 0.97 and out["stego"]["above"] is True
    assert "decided the result" in out["stego"]["note"]
    assert out["scope"]["meter"] is True and "outside the scope" in out["scope"]["note"]
    assert out["unsupported"]["meter"] is False
    assert out["unsupported"]["title"] == "JPEG review required"
    assert "outside the training range" in out["unsupported"]["note"]
    assert out["cleanOnly"]["threshold"] == 0.2 and "no stego below" in out["cleanOnly"]["markText"]
    assert "held for review" in out["cleanOnly"]["note"]
    assert "6.38%" in out["cleanView"]["validated"] and "high JPEG score" in out["cleanView"]["band"]


def test_report_rows_and_limitations_describe_the_jpeg_rule():
    from app import reports
    decided = {"decision": run(V4_CLEAN_ONLY, dctr(0.1)), "branch_results": {"jpeg_dl": {"applicable": True}}}
    row = reports._jpeg_rule_rows(decided)[0]
    assert "score < 0.2 -> NO STEGO DETECTED" in row["rule"] and "never STEGO DETECTED" in row["rule"]
    lim = reports.limitations(decided)[0]
    assert lim.startswith("This image is a grayscale quality-75 JPEG") and "or STEGO DETECTED" not in lim
    outside = {"decision": run(V4_CLEAN_ONLY, dctr(mode="RGB")), "branch_results": {"jpeg_dl": {"applicable": True}}}
    assert "not applied to this image: colour mode" in reports._jpeg_rule_rows(outside)[0]["rule"]
    assert reports.limitations(outside)[0].startswith("This image is a JPEG outside the validated scope")
    assert reports._jpeg_rule_rows({"decision": run(V3, None, is_jpeg=False)}) == []
