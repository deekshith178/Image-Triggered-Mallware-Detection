"""
UNCERTAIN-only secondary trigger (app/ensemble/decision_policy.py): a second spatial model
may turn CLEAN into UNCERTAIN, never into STEGO_DETECTED, and only for the checkpoint the
threshold was fitted for.
"""

import json

import numpy as np
import pytest
import torch

from app.ensemble import decision_policy as dp
from app.ensemble import fusion
from app.ensemble.fusion import EnsembleDetector
from app.spatial_dl.model import SRNet

SHA = "a" * 64
BASE = dp.DecisionPolicy(name="test", stego_threshold=0.5, clean_threshold=0.5)
TRIG = dp.with_overrides(BASE, secondary_trigger_threshold=0.53, secondary_model_sha256=SHA)


def _decide(policy, conf, secondary=None, evidence=0.0):
    return dp.decide(policy, confidence=conf,
                     branch_scores={"classical": 0.0, "spatial_dl": conf, "jpeg_dl": None},
                     payload={"applicable": True, "evidence": evidence, "error": None},
                     image_size={"height": 512, "width": 512}, secondary=secondary)


def test_off_by_default_changes_nothing():
    d = _decide(BASE, 0.1, {"score": 0.99, "model_sha256": SHA})
    assert d["verdict"] == "CLEAN"
    assert d["secondary_trigger"]["enabled"] is False and d["secondary_trigger"]["fired"] is False


def test_clean_becomes_uncertain_at_or_above_threshold():
    d = _decide(TRIG, 0.1, {"score": 0.53, "model_sha256": SHA})
    assert d["verdict"] == "UNCERTAIN" and d["rule"] == "secondary_trigger"
    assert d["uncertainty_reasons"] == ["secondary_model_flag"]
    assert d["secondary_trigger"]["fired"] is True


def test_below_threshold_stays_clean():
    d = _decide(TRIG, 0.1, {"score": 0.5299, "model_sha256": SHA})
    assert d["verdict"] == "CLEAN" and d["secondary_trigger"]["fired"] is False


@pytest.mark.parametrize("conf,evidence,expected", [(0.9, 0.0, "STEGO_DETECTED"),   # band STEGO
                                                    (0.1, 50.0, "STEGO_DETECTED")])  # payload rule
def test_never_changes_stego(conf, evidence, expected):
    d = _decide(TRIG, conf, {"score": 1.0, "model_sha256": SHA}, evidence)
    assert d["verdict"] == expected
    assert "secondary_model_flag" not in d["uncertainty_reasons"]


def test_never_produces_stego_on_its_own():
    for conf in np.linspace(0.0, 0.49, 11):
        assert _decide(TRIG, float(conf), {"score": 1.0, "model_sha256": SHA})["verdict"] != "STEGO_DETECTED"


def test_uncertain_band_stays_uncertain_with_its_own_reason():
    pol = dp.DecisionPolicy(name="t", stego_threshold=0.6, clean_threshold=0.3,
                            secondary_trigger_threshold=0.5, secondary_model_sha256=SHA)
    d = _decide(pol, 0.45, {"score": 0.9, "model_sha256": SHA})
    assert d["verdict"] == "UNCERTAIN" and d["uncertainty_reasons"] == ["borderline_score"]


def test_other_checkpoint_is_not_applied_and_cautioned():
    d = _decide(TRIG, 0.1, {"score": 0.99, "model_sha256": "b" * 64})
    assert d["verdict"] == "CLEAN"
    caution = [r for r in d["reasons"] if r["code"] == "secondary_not_validated"]
    assert caution and caution[0]["blocking"] is False
    assert d["secondary_trigger"]["validated_for_model"] is False


@pytest.mark.parametrize("secondary", [None, {"score": None}, {"score": float("nan")}, {"score": 1.7}])
def test_missing_or_invalid_score_is_not_checked(secondary):
    d = _decide(TRIG, 0.1, secondary)
    assert d["verdict"] == "CLEAN" and d["secondary_trigger"]["checked"] is False


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, float("nan"), True])
def test_invalid_threshold_rejected(bad):
    with pytest.raises(ValueError):
        dp.DecisionPolicy(secondary_trigger_threshold=bad)


def test_policy_file_roundtrip_and_old_files(tmp_path):
    path = tmp_path / "p.json"
    dp.save_policy(TRIG, str(path))
    loaded, problem = dp.load_policy(str(path))
    assert problem is None
    assert loaded.secondary_trigger_threshold == 0.53 and loaded.secondary_model_sha256 == SHA
    old = json.loads(path.read_text())
    for k in ("secondary_trigger_threshold", "secondary_model_sha256", "secondary_validation"):
        old.pop(k)
    path.write_text(json.dumps(old))
    loaded, problem = dp.load_policy(str(path))
    assert problem is None and loaded.secondary_trigger_threshold is None


def test_shipped_policy_has_trigger_off():
    loaded, problem = dp.load_policy("models/decision_policy.json")
    if problem is None and loaded.name != dp.DecisionPolicy().name:
        assert loaded.secondary_trigger_threshold is None


def test_analyze_passes_robust_score_to_the_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    robust = tmp_path / "robust.pt"
    torch.manual_seed(0)
    torch.save({"model_state_dict": SRNet(2, 3).state_dict(), "arch": "srnet", "in_channels": 3,
                "img_size": 256, "crop_mode": "topleft"}, robust)
    sha = dp.file_sha256(str(robust))
    policy = dp.DecisionPolicy(name="t", stego_threshold=0.99, clean_threshold=0.99,
                               secondary_trigger_threshold=1e-6, secondary_model_sha256=sha)
    img = np.random.default_rng(0).integers(30, 220, (256, 256, 3), dtype=np.uint8)
    res = EnsembleDetector(decision_policy=policy, robust_spatial_model_path=str(robust)).analyze(img, "trig")
    st = res["decision"]["secondary_trigger"]
    assert st["checked"] is True and st["validated_for_model"] is True
    assert st["score"] == res["report_only_models"]["spatial_dl_robust"]["score"]
    if res["decision"]["band_verdict"] == "CLEAN" and res["decision"]["rule"] != "payload_override":
        assert res["verdict"] == "UNCERTAIN" and res["decision"]["rule"] == "secondary_trigger"
    assert res["verdict"] != "STEGO_DETECTED" or res["decision"]["rule"] != "secondary_trigger"
