"""
JPEG model status in /health, /ready and the dashboard services panel: an untrained JPEG CNN
is reported as "not trained (JPEG verdicts are UNCERTAIN)", and the display-only DCTR
detector has its own status.
"""

import os

from fastapi.testclient import TestClient

from app import main
from tests.test_dashboard_view import needs_node, run_view
from tests.test_jpeg_dctr_detector import fake_model

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
client = TestClient(main.app)


def test_health_reports_dctr_states_and_notes(tmp_path, monkeypatch):
    model = fake_model(tmp_path / "m.npz")
    monkeypatch.setattr(main.detector, "jpeg_dctr_model_path", str(model))
    body = client.get("/health").json()
    assert body["models"]["jpeg_dctr"] == "loaded"
    rule = body["decision_policy"]["jpeg_rule"]
    if rule["enabled"]:                                    # abstain-v4
        assert "never STEGO DETECTED" in body["model_notes"]["jpeg_dctr"] and rule["can_flag"] is False
        assert rule["scope"] == {"mode": "L", "quality": 75, "width": 512, "height": 512}
    else:
        assert "display-only" in body["model_notes"]["jpeg_dctr"]
    if body["models"]["jpeg_dl"] == "missing":
        assert "UNCERTAIN" in body["model_notes"]["jpeg_dl"]
    monkeypatch.setattr(main.detector, "jpeg_dctr_model_path", str(tmp_path / "absent.npz"))
    assert client.get("/health").json()["models"]["jpeg_dctr"] == "missing"
    monkeypatch.setattr(main.detector, "jpeg_dctr_model_path", None)
    assert client.get("/health").json()["models"]["jpeg_dctr"] == "not_configured"
    assert str(tmp_path) not in client.get("/health").text


def test_ready_loads_dctr_but_never_requires_it(tmp_path, monkeypatch):
    model = fake_model(tmp_path / "m.npz")
    monkeypatch.setattr(main.detector, "jpeg_dctr_model_path", str(model))
    entry = client.get("/ready").json()["models"]["jpeg_dctr"]
    rule_on = client.get("/health").json()["decision_policy"]["jpeg_rule"]["enabled"]
    assert entry == {"state": "loaded", "required": False, "display_only": not rule_on}
    broken = tmp_path / "broken.npz"
    broken.write_bytes(b"not a model")
    monkeypatch.setattr(main.detector, "jpeg_dctr_model_path", str(broken))
    res = client.get("/ready")
    entry = res.json()["models"]["jpeg_dctr"]
    assert entry["state"] == "failed" and entry["required"] is False
    assert str(tmp_path) not in res.text
    monkeypatch.setattr(main.detector, "jpeg_dctr_model_path", None)
    assert client.get("/ready").json()["models"]["jpeg_dctr"]["state"] == "not_configured"


def test_services_panel_has_a_dctr_row():
    html = open(os.path.join(PROJECT_ROOT, "app", "static", "index.html"), encoding="utf-8").read()
    for detector, field in (("DCTR", "jpegDctrHealth"), ("CNN", "jpegCnnHealth")):
        assert f'<dt>Report-only JPEG detector ({detector})</dt><dd id="{field}">' in html
    js = open(os.path.join(PROJECT_ROOT, "app", "static", "dashboard.js"), encoding="utf-8").read()
    assert "View.healthLabels(health)" in js and "Weights missing" not in js


@needs_node
def test_health_labels():
    out = run_view("""return {
      now: V.healthLabels({models: {spatial_dl: "loaded", jpeg_dl: "missing", jpeg_dctr: "loaded"}}),
      missing: V.healthLabels({models: {spatial_dl: "missing", jpeg_dl: "loaded", jpeg_dctr: "missing"}}),
      old: V.healthLabels({models: {spatial_dl: "loaded", jpeg_dl: "missing"}}),
      none: V.healthLabels(null),
      v4: V.healthLabels({models: {spatial_dl: "loaded", jpeg_dl: "missing", jpeg_dctr: "loaded"},
                          decision_policy: {jpeg_rule: {enabled: true, can_flag: false}}})};""")
    assert out["v4"]["jpegDctr"] == "Loaded · can clear grayscale quality-75 JPEGs (never flags)"
    assert out["v4"]["jpeg"] == "Not trained (other JPEGs are UNCERTAIN)"
    assert out["now"] == {"classical": "Available", "spatial": "Checkpoint present",
                          "jpeg": "Not trained (JPEG verdicts are UNCERTAIN)",
                          "jpegDctr": "Loaded · display-only (not in the verdict)",
                          "jpegCnn": "Not reported by this server"}
    assert out["missing"]["spatial"] == "Weights missing" and out["missing"]["jpeg"] == "Checkpoint present"
    assert out["missing"]["jpegDctr"] == "Not installed"
    assert out["old"]["jpegDctr"] == "Not reported by this server"
    assert out["none"]["jpeg"].startswith("Not trained")


# --- JPEG result wording -------------------------------------------------------------------

def test_jpeg_reason_no_longer_claims_no_validated_detector():
    from app.ensemble import decision_policy as dp
    d = dp.decide(dp.DecisionPolicy(), confidence=0.3, is_jpeg=True,
                  branch_scores={"classical": 0.0, "spatial_dl": 0.3, "jpeg_dl": None},
                  payload={"applicable": False}, image_size={"height": 512, "width": 512})
    reason = next(r for r in d["reasons"] if r["code"] == dp.UNSUPPORTED_INPUT)
    assert d["verdict"] == dp.UNCERTAIN
    assert "no JPEG-domain detector has been validated" not in reason["message"]
    assert "display-only" in reason["message"] and "pixel LSBs" in reason["message"]


@needs_node
def test_degraded_notice_explains_the_untrained_jpeg_cnn():
    out = run_view("""
      const jpegOnly = {degraded: true, branch_results: {jpeg_dl: {applicable: true, weights_loaded: false},
                        spatial_dl: {available: true}, classical: {available: true}}};
      const spatialMissing = {degraded: true, branch_results: {jpeg_dl: {applicable: false},
                              spatial_dl: {available: false}, classical: {available: true}}};
      const decided = {...jpegOnly, decision: {jpeg_rule: {applied: true}}};
      return {jpeg: V.degradedText(jpegOnly), other: V.degradedText(spatialMissing), decided: V.degradedText(decided),
              none: V.degradedText({degraded: false})};""")
    assert out["jpeg"].startswith("JPEG file: no verdict")
    assert "JPEG detector (DCTR)" in out["jpeg"]
    assert out["other"].startswith("Limited analysis: some models were unavailable")
    assert out["none"] == ""
    assert "\"JPEG detector (DCTR)\" score" in out["decided"]
