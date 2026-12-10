"""
Policy "abstain-v3": the score band alone never reports STEGO_DETECTED
(`band_decides_stego = false`, reason `band_only_evidence`). Covers the policy field, decide(),
the shipped file, /health, the report wording and the dashboard band text.
"""

import json
import os

import pytest
from fastapi.testclient import TestClient

from app import reports
from app.ensemble import decision_policy as dp
from tests.test_dashboard_view import needs_node, run_view

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SHIPPED = os.path.join(PROJECT_ROOT, "models", "decision_policy.json")
V3 = dp.DecisionPolicy(name="v3-test", stego_threshold=0.49, clean_threshold=0.49, band_decides_stego=False)
V2 = dp.DecisionPolicy(name="v2-test", stego_threshold=0.49, clean_threshold=0.49)


def run(policy, confidence, evidence=0.0, **kw):
    args = dict(confidence=confidence, branch_scores={"classical": 1.0, "spatial_dl": 0.6, "jpeg_dl": None},
                payload={"applicable": True, "evidence": evidence, "error": None},
                image_size={"height": 512, "width": 512})
    args.update(kw)
    return dp.decide(policy, **args)


def test_default_is_true_and_old_files_load_unchanged():
    assert dp.DecisionPolicy().band_decides_stego is True
    old = dp.DecisionPolicy.from_dict({"name": "old", "stego_threshold": 0.5, "clean_threshold": 0.5})
    assert old.band_decides_stego is True and old.band_stego_validation == {}
    assert dp.legacy_policy().band_decides_stego is True


@pytest.mark.parametrize("bad", ["false", 0, None])
def test_non_boolean_value_is_rejected(bad):
    with pytest.raises(ValueError, match="band_decides_stego"):
        dp.DecisionPolicy(band_decides_stego=bad)


def test_band_stego_becomes_uncertain_with_reason():
    d = run(V3, 0.72)
    assert d["verdict"] == dp.UNCERTAIN and d["rule"] == "abstain" and d["band_verdict"] == dp.STEGO
    assert d["uncertainty_reasons"] == [dp.BAND_ONLY_EVIDENCE] and d["band_decides_stego"] is False
    reason = d["reasons"][-1]
    assert reason["blocks"] == [dp.STEGO] and reason["blocking"] is True
    assert reason["title"] == dp.REASON_TITLES[dp.BAND_ONLY_EVIDENCE] and "0.72" in reason["message"]
    assert run(V2, 0.72)["verdict"] == dp.STEGO                     # the old behaviour, unchanged


def test_payload_rule_still_decides_stego():
    d = run(V3, 0.9, evidence=12.0)
    assert d["verdict"] == dp.STEGO and d["rule"] == "payload_override"
    assert dp.BAND_ONLY_EVIDENCE not in [r["code"] for r in d["reasons"]]


def test_clean_band_and_threshold_boundary():
    clean = run(V3, 0.2)
    assert clean["verdict"] == dp.CLEAN and clean["reasons"] == []
    assert run(V3, 0.49)["verdict"] == dp.UNCERTAIN                 # at the threshold the band says STEGO
    assert run(V3, 0.4899)["verdict"] == dp.CLEAN


def test_other_blocking_reasons_keep_their_own_explanation():
    d = run(V3, 0.9, image_size={"height": 100, "width": 512})      # unsupported_input decides
    assert d["verdict"] == dp.UNCERTAIN and dp.UNSUPPORTED_INPUT in d["uncertainty_reasons"]
    assert dp.BAND_ONLY_EVIDENCE not in [r["code"] for r in d["reasons"]]


def test_secondary_trigger_and_round_trip(tmp_path):
    pol = dp.DecisionPolicy(stego_threshold=0.49, clean_threshold=0.49, band_decides_stego=False,
                            secondary_trigger_threshold=0.5)
    d = run(pol, 0.2, secondary={"score": 0.9, "model_sha256": None})
    assert d["verdict"] == dp.UNCERTAIN and d["rule"] == "secondary_trigger"
    path = tmp_path / "p.json"
    dp.save_policy(dp.replace(V3, band_stego_validation={"x": 1}), str(path))
    back, problem = dp.load_policy(str(path))
    assert problem is None and back.band_decides_stego is False and back.band_stego_validation == {"x": 1}


@pytest.mark.skipif(not os.path.isfile(SHIPPED), reason="models/decision_policy.json not present")
def test_shipped_policy_keeps_abstain_v3_rules_with_recorded_evidence():
    data = json.load(open(SHIPPED, encoding="utf-8"))
    policy = dp.DecisionPolicy.from_dict(data)
    assert policy.name.startswith(("abstain-v3", "abstain-v4")) and policy.band_decides_stego is False  # v4 adds only the JPEG rule
    assert policy.stego_threshold == policy.clean_threshold == 0.4913     # thresholds as in abstain-v2
    ev = policy.band_stego_validation
    assert ev["external_val_clean"]["false_stego_after"] == 0
    assert ev["ninja_covers_frozen_test"]["false_stego_before"] == 109
    assert ev["project_test_deleaked"]["false_stego"] == 0


def test_health_reports_whether_the_score_alone_can_flag(shipped_policy):
    from app.main import app
    state = TestClient(app).get("/health").json()["decision_policy"]
    assert state["score_alone_can_flag"] is (not os.path.isfile(SHIPPED))


def test_report_wording():
    assert "never reports STEGO DETECTED" in reports._band_rule({"stego_detected": 0.49, "uncertain": 0.49}, False)
    assert reports._band_rule({"stego_detected": 0.49, "uncertain": 0.49}).startswith("STEGO DETECTED if")
    result = {"decision": {"band_decides_stego": False}, "fusion": {"thresholds": {"stego_detected": 0.49, "uncertain": 0.49,
                                                                                    "source": "fitted on validation data"}}}
    rows = reports.thresholds(result)
    assert "band_only_evidence" in rows[0]["rule"]


@needs_node
def test_dashboard_band_text():
    band = run_view("""return V.decisionView({decision: {band_decides_stego: false,
        thresholds: {stego_detected: 0.49, clean_below: 0.49}, reasons: []}}).band;""")
    assert band.endswith("a high score alone is UNCERTAIN; flagging needs payload evidence")
    old = run_view("""return V.decisionView({decision: {thresholds: {stego_detected: 0.49, clean_below: 0.49}, reasons: []}}).band;""")
    assert "payload evidence" not in old
