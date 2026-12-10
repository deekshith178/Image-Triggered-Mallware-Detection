"""
Final-verdict decision policy (app/ensemble/decision_policy.py), its validation-only
threshold fitting (app/evaluation/thresholding.select_abstention_thresholds), and how the
decision and its uncertainty reasons reach the API, the report and the dashboard.

Covers threshold boundaries, missing outputs, non-finite scores, unsupported inputs, the
checkpoint tie, policy-file loading, and the legacy policy as the comparison baseline.
"""

import io
import json
import math
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.ensemble import decision_policy as dp
from app.ensemble import fusion
from app.ensemble.fusion import EnsembleDetector
from app.evaluation.calibration import ProbabilityCalibrator
from app.evaluation.thresholding import select_abstention_thresholds
from tests.test_dashboard_view import needs_node, run_view
from tests.test_sequential_lsb import ETH, embed_sequential, textured_cover

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FULL = {"height": 512, "width": 512}
GOOD_PAYLOAD = {"applicable": True, "evidence": 0.0, "error": None}


def decide(policy=None, confidence=0.2, spatial=0.3, classical=0.0, payload=GOOD_PAYLOAD,
           is_jpeg=False, image_size=FULL, sha=None, reasons=None):
    return dp.decide(policy or dp.DecisionPolicy(), confidence=confidence,
                     branch_scores={"classical": classical, "spatial_dl": spatial, "jpeg_dl": None},
                     branch_reasons=reasons or {}, payload=payload, is_jpeg=is_jpeg,
                     image_size=image_size, spatial_model_sha256=sha)


def codes(d, blocking=None):
    return [r["code"] for r in d["reasons"] if blocking is None or r["blocking"] is blocking]


# --- Threshold boundaries --------------------------------------------------------------------

@pytest.mark.parametrize("score, verdict", [
    (0.55, "STEGO_DETECTED"),        # at the STEGO threshold: inclusive
    (0.5499, "UNCERTAIN"),
    (0.35, "UNCERTAIN"),             # at the clean threshold: CLEAN is strictly below
    (0.3499, "CLEAN"),
    (0.0, "CLEAN"),
    (1.0, "STEGO_DETECTED"),
])
def test_band_boundaries(score, verdict):
    d = decide(confidence=score)
    assert d["verdict"] == verdict and d["band_verdict"] == verdict
    assert d["abstained"] is (verdict == "UNCERTAIN")
    if verdict == "UNCERTAIN":
        assert d["uncertainty_reasons"] == ["borderline_score"]
        assert "uncertainty region" in d["reasons"][0]["message"]
    else:
        assert d["uncertainty_reasons"] == [] and d["rule"] == "score_band"


def test_fitted_thresholds_apply_at_their_exact_values():
    p = dp.DecisionPolicy(stego_threshold=0.4123, clean_threshold=0.2001)
    assert decide(p, confidence=0.4123)["verdict"] == "STEGO_DETECTED"
    assert decide(p, confidence=0.4122)["verdict"] == "UNCERTAIN"
    assert decide(p, confidence=0.2001)["verdict"] == "UNCERTAIN"
    assert decide(p, confidence=0.2000)["verdict"] == "CLEAN"


def test_equal_thresholds_leave_no_uncertainty_region():
    p = dp.DecisionPolicy(stego_threshold=0.5, clean_threshold=0.5)
    assert decide(p, confidence=0.5)["verdict"] == "STEGO_DETECTED"
    assert decide(p, confidence=0.4999)["verdict"] == "CLEAN"


def test_disabled_sides():
    never_clean = dp.DecisionPolicy(stego_threshold=0.6, clean_threshold=None)
    assert decide(never_clean, confidence=0.0)["verdict"] == "UNCERTAIN"
    assert decide(never_clean, confidence=0.6)["verdict"] == "STEGO_DETECTED"
    never_stego = dp.DecisionPolicy(stego_threshold=None, clean_threshold=0.1)
    assert decide(never_stego, confidence=1.0)["verdict"] == "UNCERTAIN"
    assert decide(never_stego, confidence=0.05)["verdict"] == "CLEAN"


@pytest.mark.parametrize("kwargs", [
    {"stego_threshold": float("nan")}, {"clean_threshold": float("inf")},
    {"stego_threshold": 1.5}, {"clean_threshold": -0.1}, {"stego_threshold": True},
    {"stego_threshold": 0.3, "clean_threshold": 0.4},
    {"payload_evidence_threshold": 0.0}, {"payload_evidence_threshold": float("nan")},
    {"min_image_side": 0},
])
def test_invalid_policy_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        dp.DecisionPolicy(**kwargs)


# --- Missing outputs -------------------------------------------------------------------------

@pytest.mark.parametrize("branch", ["spatial_dl", "classical"])
def test_missing_required_branch_abstains_even_with_a_decisive_score(branch):
    scores = {"spatial": 0.99, "classical": 1.0}
    scores[{"spatial_dl": "spatial", "classical": "classical"}[branch]] = None
    d = decide(confidence=0.99, reasons={branch: "no trained spatial checkpoint"}, **scores)
    assert d["verdict"] == "UNCERTAIN" and d["rule"] == "abstain"
    assert d["uncertainty_reasons"] == ["detector_unavailable"]
    reason = d["reasons"][0]
    assert reason["branch"] == branch and reason["blocking"] is True
    if branch == "spatial_dl":
        assert "no trained spatial checkpoint" in reason["message"]


def test_failed_payload_check_blocks_only_clean():
    failed = {"applicable": True, "evidence": None, "error": "stream decode failed"}
    clean = decide(confidence=0.1, payload=failed)
    assert clean["verdict"] == "UNCERTAIN" and clean["uncertainty_reasons"] == ["detector_unavailable"]
    assert "stream decode failed" in clean["reasons"][0]["message"]
    stego = decide(confidence=0.9, payload=failed)
    assert stego["verdict"] == "STEGO_DETECTED" and stego["abstained"] is False
    assert codes(stego, blocking=False) == ["detector_unavailable"]      # kept as a caution
    borderline = decide(confidence=0.45, payload=failed)
    assert borderline["uncertainty_reasons"] == ["borderline_score"]


def test_payload_not_applicable_is_not_a_failure():
    d = decide(confidence=0.1, payload={"applicable": False})
    assert d["verdict"] == "CLEAN" and d["reasons"] == []


def test_required_branches_are_configurable():
    p = dp.DecisionPolicy(required_branches=("classical",))
    d = decide(p, confidence=0.1, spatial=None)
    assert d["verdict"] == "CLEAN"


# --- Non-finite scores -----------------------------------------------------------------------

@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1.5, -0.2, "abc", True])
def test_non_finite_or_out_of_range_branch_score(bad):
    d = decide(confidence=0.9, spatial=bad)
    assert d["verdict"] == "UNCERTAIN"
    assert d["uncertainty_reasons"] == ["non_finite_score"]
    assert d["reasons"][0]["branch"] == "spatial_dl"


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), 1.01])
def test_non_finite_combined_score(bad):
    d = decide(confidence=bad)
    assert d["verdict"] == "UNCERTAIN" and d["score"] is None and d["band_verdict"] is None
    assert "non_finite_score" in d["uncertainty_reasons"]


@pytest.mark.parametrize("evidence", [float("nan"), float("inf"), "x"])
def test_non_finite_payload_evidence_never_fires(evidence):
    d = decide(confidence=0.1, payload={"applicable": True, "evidence": evidence})
    assert d["payload_override"]["fired"] is False and d["verdict"] == "UNCERTAIN"
    assert d["uncertainty_reasons"] == ["detector_unavailable"]


def test_non_finite_score_does_not_block_a_fired_payload_rule():
    d = decide(confidence=float("nan"), payload={"applicable": True, "evidence": 12.0})
    assert d["verdict"] == "STEGO_DETECTED" and d["rule"] == "payload_override"
    assert "non_finite_score" in codes(d, blocking=False)


# --- Unsupported inputs ----------------------------------------------------------------------

def test_jpeg_input_abstains():
    d = decide(confidence=0.9, is_jpeg=True, payload={"applicable": False})
    assert d["verdict"] == "UNCERTAIN" and d["uncertainty_reasons"] == ["unsupported_input"]
    assert "JPEG" in d["reasons"][0]["message"]


@pytest.mark.parametrize("size", [{"height": 100, "width": 300}, {"height": 255, "width": 512},
                                  {"height": 1, "width": 1}])
def test_image_smaller_than_model_window_abstains(size):
    d = decide(confidence=0.05, image_size=size)
    assert d["verdict"] == "UNCERTAIN" and d["uncertainty_reasons"] == ["unsupported_input"]
    assert "nearest" in d["reasons"][0]["message"]


def test_exactly_one_window_is_supported():
    assert decide(confidence=0.05, image_size={"height": 256, "width": 256})["verdict"] == "CLEAN"


def test_small_image_with_text_payload_is_still_flagged_with_a_caution():
    d = decide(confidence=0.05, image_size={"height": 128, "width": 128},
               payload={"applicable": True, "evidence": 30.0})
    assert d["verdict"] == "STEGO_DETECTED" and d["rule"] == "payload_override"
    assert codes(d, blocking=False) == ["unsupported_input"]


def test_unsupported_input_abstention_can_be_disabled():
    p = dp.DecisionPolicy(abstain_on_unsupported_input=False)
    assert decide(p, confidence=0.05, image_size={"height": 64, "width": 64})["verdict"] == "CLEAN"


def test_several_reasons_are_all_reported():
    d = decide(confidence=0.9, spatial=None, image_size={"height": 64, "width": 64},
               payload={"applicable": True, "evidence": None, "error": "boom"})
    assert d["verdict"] == "UNCERTAIN"
    assert set(codes(d)) == {"unsupported_input", "detector_unavailable"}
    assert set(d["uncertainty_reasons"]) == {"unsupported_input", "detector_unavailable"}


# --- Checkpoint tie --------------------------------------------------------------------------

def test_thresholds_fitted_for_another_checkpoint_are_not_applied():
    p = dp.DecisionPolicy(spatial_model_sha256="a" * 64)
    d = decide(p, confidence=0.9, sha="b" * 64)
    assert d["verdict"] == "UNCERTAIN" and d["uncertainty_reasons"] == ["policy_not_validated"]
    assert decide(p, confidence=0.9, sha="a" * 64)["verdict"] == "STEGO_DETECTED"
    unknown = decide(p, confidence=0.1, sha=None)
    assert unknown["uncertainty_reasons"] == ["policy_not_validated"]
    assert "could not be identified" in unknown["reasons"][0]["message"]
    fired = decide(p, confidence=0.1, sha="b" * 64, payload={"applicable": True, "evidence": 9.0})
    assert fired["verdict"] == "STEGO_DETECTED"


# --- Payload rule and the legacy baseline ------------------------------------------------------

@pytest.mark.parametrize("evidence, fired", [(5.0, True), (4.9999, False), (100.0, True)])
def test_payload_rule_threshold(evidence, fired):
    d = decide(confidence=0.1, payload={"applicable": True, "evidence": evidence})
    assert d["payload_override"]["fired"] is fired
    assert d["verdict"] == ("STEGO_DETECTED" if fired else "CLEAN")


def test_payload_rule_can_be_disabled():
    p = dp.DecisionPolicy(payload_override=False)
    d = decide(p, confidence=0.1, payload={"applicable": True, "evidence": 100.0})
    assert d["verdict"] == "CLEAN" and d["payload_override"]["fired"] is False


def test_legacy_policy_reproduces_the_pre_policy_rule():
    legacy = dp.legacy_policy()
    # Band 0.55 / 0.35 plus the payload rule, and no abstention for missing or small inputs.
    assert decide(legacy, confidence=0.6, spatial=None)["verdict"] == "STEGO_DETECTED"
    assert decide(legacy, confidence=0.1, image_size={"height": 8, "width": 8})["verdict"] == "CLEAN"
    assert decide(legacy, confidence=0.1, payload={"applicable": True, "evidence": None,
                                                    "error": "x"})["verdict"] == "CLEAN"
    assert decide(legacy, confidence=0.4)["verdict"] == "UNCERTAIN"
    assert decide(legacy, confidence=0.1, payload={"applicable": True, "evidence": 6.0})["verdict"] \
        == "STEGO_DETECTED"


def test_decision_never_calls_a_score_a_probability():
    d = decide(confidence=0.4)
    assert d["score_kind"].endswith("(not a probability)")
    assert "not a probability" in d["note"]


# --- Policy file -----------------------------------------------------------------------------

def test_missing_policy_file_gives_builtin_policy(tmp_path):
    policy, problem = dp.load_policy(str(tmp_path / "absent.json"))
    assert problem is None and policy == dp.DecisionPolicy()
    assert policy.thresholds_source.startswith("legacy hand-set")


def test_policy_file_round_trip(tmp_path):
    p = dp.DecisionPolicy(name="x", stego_threshold=0.41, clean_threshold=0.2,
                          spatial_model_sha256="c" * 64, validation={"alpha": 0.01})
    path = tmp_path / "policy.json"
    dp.save_policy(p, str(path))
    loaded, problem = dp.load_policy(str(path))
    assert problem is None and loaded == p


@pytest.mark.parametrize("content", [
    "{not json", json.dumps({"schema_version": 99}),
    json.dumps({"schema_version": 1, "stego_threshold": 0.2, "clean_threshold": 0.5}),
    json.dumps({"schema_version": 1, "stego_threshold": "NaN"}),
])
def test_invalid_policy_file_falls_back_with_a_problem(tmp_path, content):
    path = tmp_path / "policy.json"
    path.write_text(content, encoding="utf-8")
    policy, problem = dp.load_policy(str(path))
    assert policy == dp.DecisionPolicy() and "legacy hand-set band" in problem


def test_env_var_selects_the_policy_file(monkeypatch, tmp_path):
    path = tmp_path / "p.json"
    dp.save_policy(dp.DecisionPolicy(name="from-env", stego_threshold=0.5, clean_threshold=0.1), str(path))
    monkeypatch.setenv(dp.POLICY_FILE_ENV, str(path))
    policy, _ = EnsembleDetector().current_policy()
    assert policy.name == "from-env"


# --- Fitting on validation data --------------------------------------------------------------

def test_abstention_thresholds_control_class_conditional_rates():
    rng = np.random.default_rng(0)
    clean = rng.uniform(0.0, 0.6, 999)
    stego = rng.uniform(0.3, 1.0, 999)
    y = np.r_[np.zeros(999), np.ones(999)]
    s = np.r_[clean, stego]
    fit = select_abstention_thresholds(y, s, alpha=0.01, beta=0.05)
    t_s, t_c = fit["stego_threshold"], fit["clean_threshold"]
    assert t_c < t_s
    assert (1 + np.sum(clean >= t_s)) / 1000 <= 0.01
    assert (1 + np.sum(stego < t_c)) / 1000 <= 0.05
    # Smallest / largest such thresholds: one step further breaks the bound.
    assert (1 + np.sum(clean >= np.max(s[s < t_s]))) / 1000 > 0.01
    assert (1 + np.sum(stego < np.min(s[s > t_c]))) / 1000 > 0.05
    assert fit["clean_false_alarm_rate"] == round(np.mean(clean >= t_s), 6)
    assert fit["stego_miss_rate"] == round(np.mean(stego < t_c), 6)
    # Independent of the class mix: duplicating stego scores leaves the STEGO side unchanged.
    fit2 = select_abstention_thresholds(np.r_[y, np.ones(999)], np.r_[s, stego], alpha=0.01, beta=0.05)
    assert fit2["stego_threshold"] == t_s


def test_infeasible_alpha_disables_the_stego_side():
    y = np.r_[np.zeros(50), np.ones(50)]
    s = np.r_[np.linspace(0, 0.5, 50), np.linspace(0.5, 1, 50)]
    fit = select_abstention_thresholds(y, s, alpha=0.01, beta=0.05)   # 1/51 > 0.01
    assert fit["stego_threshold"] is None and fit["stego_side_feasible"] is False
    assert fit["min_achievable_alpha"] == round(1 / 51, 6)
    p = dp.DecisionPolicy(stego_threshold=fit["stego_threshold"], clean_threshold=fit["clean_threshold"])
    assert decide(p, confidence=1.0)["verdict"] == "UNCERTAIN"


def test_separable_scores_cross_and_leave_no_region():
    y = np.r_[np.zeros(500), np.ones(500)]
    s = np.r_[np.linspace(0, 0.3, 500), np.linspace(0.7, 1, 500)]
    fit = select_abstention_thresholds(y, s, alpha=0.01, beta=0.05)
    assert fit["crossed"] is True and fit["clean_threshold"] == fit["stego_threshold"]
    assert fit["clean_abstention_rate"] == 0 and fit["stego_abstention_rate"] == 0


@pytest.mark.parametrize("y, s, kw", [
    ([0, 1], [0.1, float("nan")], {}), ([0, 0], [0.1, 0.2], {}), ([0, 1], [0.1], {}),
    ([0, 1], [0.1, 0.9], {"alpha": 0.0}), ([0, 1], [0.1, 0.9], {"beta": 1.0}),
])
def test_fitting_rejects_bad_input(y, s, kw):
    with pytest.raises(ValueError):
        select_abstention_thresholds(y, s, **kw)


def test_isotonic_calibrator_survives_save_and_load(tmp_path):
    rng = np.random.default_rng(1)
    s = rng.uniform(0, 1, 400)
    y = (rng.uniform(0, 1, 400) < s).astype(int)
    cal = ProbabilityCalibrator("isotonic").fit(s, y)
    cal.save(tmp_path / "iso.json")
    loaded = ProbabilityCalibrator.load(tmp_path / "iso.json")
    grid = np.linspace(-0.5, 1.5, 101)
    assert np.allclose(loaded.predict_proba(grid), cal.predict_proba(grid), atol=1e-9)


# --- Through the detector, the API and the report ------------------------------------------------

@pytest.fixture
def fixed_branches(monkeypatch, tmp_path):
    def apply(spatial_score=0.1, classical="CLEAN", trained=True, rs=0.0):
        def predict(rgb_np, model_path=None, tiled=True):
            return {"model": "SRNet", "score": spatial_score, "flagged": False,
                    "weights_loaded": trained, "tiles_scored": 4, "crop_mode": "tiled_256",
                    "winning_tile": None, "winning_tile_original": None,
                    "winning_tile_index": None, "tile_scores": [spatial_score]}
        monkeypatch.setattr(fusion, "predict_spatial_dl", predict)
        monkeypatch.setattr(fusion, "analyze_classical", lambda luma: {
            "consensus_verdict": classical,
            "rs_analysis": {"method": "rs_analysis", "estimated_payload": 0.0, "flagged": False}})
        monkeypatch.setattr(fusion, "analyze_rs", lambda plane: {
            "method": "rs_analysis", "estimated_payload": rs, "flagged": rs >= 0.05})
        monkeypatch.setattr(fusion, "load_spatial_model", lambda *a, **k: (None, None, False))
        monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    return apply


def cover():
    return textured_cover(256, 256)


def test_analyze_reports_decision_and_legacy(fixed_branches):
    fixed_branches(spatial_score=0.7)          # 0.6 * 0.7 = 0.42: borderline
    res = EnsembleDetector().analyze(cover(), "dec_borderline")
    d = res["decision"]
    assert res["verdict"] == d["verdict"] == "UNCERTAIN"
    assert d["uncertainty_reasons"] == ["borderline_score"]
    assert d["legacy"] == {"verdict": "UNCERTAIN", "rule": "score_band",
                           "thresholds": d["legacy"]["thresholds"], "differs": False}
    assert res["fusion"]["thresholds"]["source"] == d["thresholds"]["source"]
    assert res["confidence"] == d["score"] == pytest.approx(0.42, abs=1e-4)


def test_untrained_spatial_model_abstains_where_legacy_decided(fixed_branches):
    fixed_branches(spatial_score=0.9, classical="STEGO_DETECTED", trained=False, rs=0.1)
    res = EnsembleDetector().analyze(cover(), "dec_untrained")
    assert res["degraded"] is True and res["confidence"] == 1.0
    assert res["verdict"] == "UNCERTAIN"
    assert res["decision"]["uncertainty_reasons"] == ["detector_unavailable"]
    assert res["decision"]["legacy"]["verdict"] == "STEGO_DETECTED"
    assert res["decision"]["legacy"]["differs"] is True


def test_override_from_verdict_is_the_policy_outcome_without_the_rule(fixed_branches):
    fixed_branches(spatial_score=0.1)
    small = embed_sequential(textured_cover(128, 128), ETH)
    res = EnsembleDetector().analyze(small, "dec_small_eth")
    assert res["verdict"] == "STEGO_DETECTED"
    assert res["verdict_override"]["applied"] is True
    assert res["verdict_override"]["from_verdict"] == "UNCERTAIN"
    assert [r["code"] for r in res["decision"]["reasons"]] == ["unsupported_input"]


def test_policy_mismatch_reaches_the_response(fixed_branches, tmp_path):
    fixed_branches(spatial_score=0.95, classical="STEGO_DETECTED", rs=0.1)
    det = EnsembleDetector(spatial_model_path=str(tmp_path / "missing.pt"),
                           decision_policy=dp.DecisionPolicy(spatial_model_sha256="d" * 64))
    res = det.analyze(cover(), "dec_mismatch")
    assert res["verdict"] == "UNCERTAIN"
    assert res["decision"]["uncertainty_reasons"] == ["policy_not_validated"]


def test_invalid_policy_file_warns_and_uses_builtin(fixed_branches, monkeypatch, tmp_path):
    fixed_branches(spatial_score=0.1)
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    monkeypatch.setenv(dp.POLICY_FILE_ENV, str(bad))
    res = EnsembleDetector().analyze(cover(), "dec_badfile")
    assert res["verdict"] == "CLEAN"
    assert any("decision policy file could not be used" in w for w in res["warnings"])


def _png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_api_report_and_assessment_expose_uncertainty_reasons(fixed_branches):
    from app.main import app
    fixed_branches(spatial_score=0.7)
    client = TestClient(app)
    body = client.post("/analyze", files={"file": ("b.png", _png(cover()), "image/png")}).json()
    assert body["verdict"] == "UNCERTAIN"
    assert body["decision"]["uncertainty_reasons"] == ["borderline_score"]
    a = body["assessment"]["decision"]
    assert a["blocking_reasons"][0]["code"] == "borderline_score" and a["cautions"] == []
    assert any(t["applies_to"] == "decision policy (abstention)" for t in body["assessment"]["thresholds"])

    report = client.get(body["report"]["json_url"]).json()
    assert report["result"]["abstained"] is True
    assert report["result"]["uncertainty_reasons"] == ["borderline_score"]
    assert report["decision"] == body["decision"]

    page = client.get(body["report"]["html_url"]).text
    assert "Why uncertain" in page and "Borderline score" in page
    assert "Decision policy and uncertainty" in page
    assert "no validated error rates are available" in page


def test_api_small_upload_abstains_with_unsupported_input(fixed_branches):
    from app.main import app
    fixed_branches(spatial_score=0.1)
    body = TestClient(app).post("/analyze", files={"file": ("s.png", _png(textured_cover(64, 64)),
                                                            "image/png")}).json()
    assert body["verdict"] == "UNCERTAIN"
    assert body["decision"]["uncertainty_reasons"] == ["unsupported_input"]
    assert body["decision"]["legacy"]["verdict"] == "CLEAN"


def test_band_rule_text_without_an_uncertainty_region():
    from app import reports
    assert reports._band_rule({"stego_detected": 0.4913, "uncertain": 0.4913}).endswith(
        "no uncertainty region (UNCERTAIN only from the abstention conditions)")
    assert reports._band_rule({"stego_detected": 0.55, "uncertain": 0.35}).endswith("otherwise UNCERTAIN")
    assert reports._band_rule({"stego_detected": None, "uncertain": 0.1}).startswith(
        "the band never returns STEGO DETECTED")


def test_report_shows_validated_rates_only_when_present():
    from app import reports
    base = {"analysis_id": "req_0000000000000_000000000000", "analysed_at_utc": "t",
            "input": {}, "analysis": {"verdict": "CLEAN", "confidence": 0.1}}
    validation = {"n_clean": 2000, "n_stego": 6000, "clean_false_alarm_rate": 0.0095,
                  "stego_miss_rate": 0.049}
    base["analysis"]["decision"] = decide(dp.DecisionPolicy(validation=validation), confidence=0.1)
    html = reports.render_html(reports.build_report(base))
    assert "clean false alarm rate" in html and "not the probability that this result is wrong" in html


# --- Dashboard view helper -------------------------------------------------------------------

@needs_node
def test_dashboard_decision_view():
    d = decide(confidence=0.9, spatial=None, image_size={"height": 64, "width": 64})
    d["legacy"] = {"verdict": "STEGO_DETECTED", "differs": True}
    caution = decide(confidence=0.05, image_size={"height": 64, "width": 64},
                     payload={"applicable": True, "evidence": 30.0})
    fitted = decide(dp.DecisionPolicy(stego_threshold=0.5, clean_threshold=0.2,
                                      validation={"n_clean": 2000, "n_stego": 6000,
                                                  "clean_false_alarm_rate": 0.01,
                                                  "stego_miss_rate": 0.05}), confidence=0.3)
    out = run_view(f"""
      const a = V.decisionView({{decision: {json.dumps(d)}}});
      const b = V.decisionView({{decision: {json.dumps(caution)}}});
      const c = V.decisionView({{decision: {json.dumps(fitted)}}});
      return {{a, b, c, none: V.decisionView({{}}), bad: V.decisionView({{decision: "x"}})}};
    """)
    a, b, c = out["a"], out["b"], out["c"]
    assert a["abstained"] is True and {r["code"] for r in a["blocking"]} == {"unsupported_input", "detector_unavailable"}
    assert a["cautions"] == [] and "STEGO DETECTED" in a["legacy"]
    assert "not fitted on validation data" in a["validated"]
    assert b["abstained"] is False and [r["code"] for r in b["cautions"]] == ["unsupported_input"]
    assert b["rule"].startswith("Decided by the payload-structure rule")
    assert "1.00%" in c["validated"] and "not the chance that this result is wrong" in c["validated"]
    assert c["band"] == "no stego below 0.2000 · flagged at ≥ 0.5000"
    same = run_view("""return V.decisionView({decision: {thresholds: {stego_detected: 0.49, clean_below: 0.49}, reasons: []}}).band;""")
    assert same.endswith("· no uncertainty region")
    assert out["none"] is None and out["bad"] is None


def test_dashboard_has_uncertainty_containers():
    html = open(os.path.join(PROJECT_ROOT, "app", "static", "index.html"), encoding="utf-8").read()
    for element in ("uncertainNotice", "uncertainReasons", "cautionNotice", "cautionReasons",
                    "decisionPolicy", "policyValidated"):
        assert f'id="{element}"' in html
    js = open(os.path.join(PROJECT_ROOT, "app", "static", "dashboard.js"), encoding="utf-8").read()
    assert "renderDecision(data)" in js


# --- The shipped policy file -----------------------------------------------------------------

SHIPPED = os.path.join(PROJECT_ROOT, "models", "decision_policy.json")


@pytest.mark.requires_checkpoint
@pytest.mark.skipif(not os.path.isfile(SHIPPED), reason="models/decision_policy.json not present")
def test_shipped_policy_is_valid_and_tied_to_the_checkpoint(shipped_policy):
    policy, problem = EnsembleDetector().current_policy()
    assert problem is None
    assert policy.validation.get("split") == "val"
    assert "fitted on validation data" in policy.thresholds_source
    ckpt = os.path.join(PROJECT_ROOT, "models", "spatial_srnet.pt")
    if not os.path.isfile(ckpt):
        pytest.skip("spatial checkpoint not present")
    assert dp.file_sha256(ckpt) == policy.spatial_model_sha256
    for key in ("clean_false_alarm_rate", "stego_miss_rate", "n_clean", "n_stego"):
        assert math.isfinite(policy.validation[key])


def test_health_reports_the_policy_in_force(monkeypatch, tmp_path):
    from app.main import app
    client = TestClient(app)
    state = client.get("/health").json()["decision_policy"]
    assert state["thresholds_source"].startswith("legacy hand-set") and "problem" not in state
    bad = tmp_path / "bad.json"
    bad.write_text("[]", encoding="utf-8")
    monkeypatch.setenv(dp.POLICY_FILE_ENV, str(bad))
    state = client.get("/health").json()["decision_policy"]
    assert "could not be used" in state["problem"] and str(tmp_path) not in json.dumps(state)


# --- Policy fit counting the payload rule ----------------------------------------------------

def test_policy_fit_thresholds_cannot_run_without_the_payload_rule():
    fitted = {"fit_mode": "policy"}
    with pytest.raises(ValueError, match="fit_mode band"):
        dp.DecisionPolicy(validation=fitted, payload_override=False)
    with pytest.raises(ValueError):
        dp.DecisionPolicy(validation=fitted, require_payload_check=False)
    diag = dp.without_payload_rule(dp.DecisionPolicy(validation=fitted))
    assert diag.payload_override is False and diag.validation == {} and "diagnostic" in diag.name
    dp.DecisionPolicy(validation={"fit_mode": "band"}, payload_override=False)   # allowed


def test_rule_positive_images_are_counted_in_both_rates():
    # Stego images caught by the rule no longer constrain the CLEAN side; a clean image the
    # rule flags is a false alarm whatever the band says.
    y = np.r_[np.zeros(1000), np.ones(1000)]
    s = np.r_[np.linspace(0.0, 0.5, 1000), np.linspace(0.0, 1.0, 1000)]
    band = select_abstention_thresholds(y, s, alpha=0.01, beta=0.05)
    rule = np.r_[np.zeros(1000, bool), s[1000:] < 0.6]          # rule catches low-score stego
    whole = select_abstention_thresholds(y, s, alpha=0.01, beta=0.05, rule_positive=rule)
    assert whole["clean_threshold"] > band["clean_threshold"]
    assert whole["rule_counted"] is True and whole["rule_positive_stego"] == int(rule.sum())
    noisy = np.r_[np.arange(1000) < 5, np.zeros(1000, bool)]     # 5 clean flagged by the rule
    tight = select_abstention_thresholds(y, s, alpha=0.01, beta=0.05, rule_positive=noisy)
    assert tight["stego_threshold"] > band["stego_threshold"]
    assert tight["clean_false_alarm_rate"] == pytest.approx(
        (np.sum(s[:1000][~noisy[:1000]] >= tight["stego_threshold"]) + 5) / 1000)
    with pytest.raises(ValueError):
        select_abstention_thresholds(y, s, rule_positive=[True])


# --- Evaluation tools on synthetic components -------------------------------------------------

def test_extracted_components_match_the_analysis(fixed_branches):
    from tools.extract_decision_components import extract_row
    from tools.evaluate_decision_policy import decide_row, fused_confidence
    fixed_branches(spatial_score=0.7, classical="STEGO_DETECTED", rs=0.1)
    img = embed_sequential(cover(), ETH)
    res = EnsembleDetector().analyze(img, "dec_extract")
    row = extract_row(img, ["classical", "payload"], "unused")
    assert row["classical_vote"] == 1.0 and row["classical_error"] == ""
    assert row["payload_evidence"] == res["branch_results"]["payload_structure"]["evidence"]
    comp = {"vote": row["classical_vote"], "spatial": 0.7, "evidence": row["payload_evidence"],
            "payload_error": "", "height": 256, "width": 256}
    conf = fused_confidence(comp)
    assert conf == res["confidence"]
    d = decide_row(dp.DecisionPolicy(), comp, None, conf)
    assert d["verdict"] == res["verdict"] and d["rule"] == res["decision"]["rule"]


def _write_components(directory, split, rows, sha="e" * 64):
    import csv
    sp = directory / f"components_{split}_spatial.csv"
    cl = directory / f"components_{split}_classical.csv"
    with open(sp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "label", "algorithm", "variant", "cover_id", "height", "width",
                    "seconds", "spatial_score", "spatial_tiles", "spatial_error"])
        for i, (label, fam, s, v, e) in enumerate(rows):
            w.writerow([f"{split}/{i}.png", label, fam, fam, i, 512, 512, 0.1, s, 4, ""])
    with open(cl, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "label", "algorithm", "variant", "cover_id", "height", "width",
                    "seconds", "classical_vote", "classical_consensus", "classical_rs_estimate",
                    "classical_error", "payload_evidence", "payload_error"])
        for i, (label, fam, s, v, e) in enumerate(rows):
            w.writerow([f"{split}/{i}.png", label, fam, fam, i, 512, 512, 0.1, v, "CLEAN", 0.0, "", e, ""])
    (directory / f"components_{split}_spatial.meta.json").write_text(json.dumps(
        {"manifest": f"data\processed\manifest_{split}.csv", "spatial_model": "m.pt",
         "spatial_model_sha256": sha}), encoding="utf-8")


def test_evaluate_decision_policy_end_to_end(tmp_path):
    from tools import evaluate_decision_policy as tool
    rng = np.random.default_rng(3)

    def split_rows(n):
        rows = [(0, "clean", float(rng.uniform(0.3, 0.8)), 0.0, 0.0) for _ in range(n)]
        rows += [(1, "js", float(rng.uniform(0.7, 1.0)), 0.5, 50.0) for _ in range(n)]
        rows += [(1, "ethereum", float(rng.uniform(0.3, 0.8)), 0.0, float(rng.choice([0.0, 20.0])))
                 for _ in range(n)]
        return rows
    _write_components(tmp_path, "val", split_rows(300))
    _write_components(tmp_path, "test", split_rows(200))
    out = tmp_path / "out"
    tool.main(["--components", str(tmp_path), "--out", str(out), "--alpha", "0.01", "--beta", "0.05",
               "--write_policy", str(tmp_path / "policy.json")])
    res = json.loads((out / "results.json").read_text("utf-8"))
    assert res["val"]["n"] == 900 and res["test"]["n"] == 600
    assert res["chosen"]["fit"]["n_clean"] == 300
    legacy = res["test_results"]["legacy (0.55/0.35 + payload rule)"]
    fitted = res["test_results"]["fitted policy (+ payload rule)"]
    for r in (legacy, fitted):
        assert r["n"] == 600 and r["decided"] + r["abstained"] == 600
        assert r["tp"] + r["fp"] + r["tn"] + r["fn"] == r["decided"]
    degraded = res["test_results"]["DEGRADED spatial missing: fitted policy"]
    assert degraded["uncertainty_reasons"].get("detector_unavailable", 0) > 0
    policy, problem = dp.load_policy(str(tmp_path / "policy.json"))
    assert problem is None and policy.validation["fit_mode"] == "policy"
    assert policy.validation["manifest"] == "data/processed/manifest_val.csv"
    assert policy.spatial_model_sha256 == "e" * 64
    assert "## Test comparison" in (out / "summary.md").read_text("utf-8")


def test_evaluate_refuses_mismatched_checkpoints(tmp_path):
    from tools import evaluate_decision_policy as tool
    rows = [(0, "clean", 0.3, 0.0, 0.0), (1, "js", 0.9, 1.0, 50.0)]
    _write_components(tmp_path, "val", rows, sha="a" * 64)
    _write_components(tmp_path, "test", rows, sha="b" * 64)
    with pytest.raises(SystemExit, match="different checkpoints"):
        tool.main(["--components", str(tmp_path), "--out", str(tmp_path / "o")])
