"""
Payload-structure branch in the ensemble (app/ensemble/fusion.py).

prefix_lsb_text runs beside the weighted fusion. It is never fused: when its text evidence
reaches PAYLOAD_EVIDENCE_THRESHOLD it raises the verdict to STEGO_DETECTED and says why,
leaving `confidence`, the fusion weights and `fusion.components` untouched.
"""

import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.ensemble import fusion
from app.ensemble.fusion import (FUSION_WEIGHTS, PAYLOAD_EVIDENCE_THRESHOLD, EnsembleDetector,
                                 verdict_for)
from tests.test_sequential_lsb import ETH, SCRIPT, embed_sequential, textured_cover

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ETH_IMAGE = os.path.join(PROJECT_ROOT, "dataset", "test", "test", "stego", "image_04001_eth_0.png")
ETH_COVER = os.path.join(PROJECT_ROOT, "dataset", "test", "test", "clean", "04001.png")


def COVER():
    # One full 256 px model window: smaller images are outside the decision policy's
    # validated input scope and would abstain for that reason instead.
    return textured_cover(256, 256)


def _fake_spatial(score):
    def predict(rgb_np, model_path=None, tiled=True):
        return {"model": "SRNet", "score": score, "flagged": score >= 0.5, "weights_loaded": True,
                "tiles_scored": 1, "crop_mode": "tiled_256", "winning_tile": None,
                "winning_tile_original": None, "winning_tile_index": None, "tile_scores": [score]}
    return predict


def _classical(verdict="CLEAN"):
    def analyze(luma):
        return {"consensus_verdict": verdict,
                "rs_analysis": {"method": "rs_analysis", "estimated_payload": 0.0, "flagged": False}}
    return analyze


@pytest.fixture
def fixed_branches(monkeypatch, tmp_path):
    """Spatial and classical branches with fixed, known outputs; no Grad-CAM model load."""
    def apply(spatial_score=0.1, classical="CLEAN"):
        monkeypatch.setattr(fusion, "predict_spatial_dl", _fake_spatial(spatial_score))
        monkeypatch.setattr(fusion, "analyze_classical", _classical(classical))
        monkeypatch.setattr(fusion, "analyze_rs",
                            lambda plane: {"method": "rs_analysis", "estimated_payload": 0.0,
                                           "flagged": False})
        monkeypatch.setattr(fusion, "load_spatial_model", lambda *a, **k: (None, None, False))
        monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    return apply


def test_text_payload_raises_verdict_without_touching_fusion(fixed_branches):
    fixed_branches(spatial_score=0.1)
    res = EnsembleDetector().analyze(embed_sequential(COVER(), ETH), "payload_raise")

    payload = res["branch_results"]["payload_structure"]
    assert payload["available"] is True and payload["flagged"] is True
    assert payload["evidence"] >= PAYLOAD_EVIDENCE_THRESHOLD
    assert payload["best"]["stream"] == "BGR"

    # The fused score and its band are unchanged; only the top-level verdict is raised.
    assert res["confidence"] == pytest.approx(0.6 * 0.1, abs=1e-4)
    assert res["fusion"]["verdict"] == verdict_for(res["confidence"]) == "CLEAN"
    assert res["verdict"] == "STEGO_DETECTED"
    override = res["verdict_override"]
    assert override["applied"] is True
    assert override["from_verdict"] == "CLEAN" and override["to_verdict"] == "STEGO_DETECTED"
    assert "decodes to text" in override["reason"] and "not a general" in override["reason"]

    # Weights and components are exactly the documented spatial + classical set.
    assert res["fusion"]["base_weights"] == FUSION_WEIGHTS
    assert res["fusion_weights"] == {"spatial_dl": 0.6, "classical": 0.4}
    assert {c["branch"] for c in res["fusion"]["components"]} == {"classical", "spatial_dl", "jpeg_dl"}
    assert res["degraded"] is False


@pytest.mark.parametrize("cover", [COVER(), np.zeros((256, 256, 3), np.uint8)],
                         ids=["textured", "black"])
def test_clean_cover_does_not_override(fixed_branches, cover):
    fixed_branches(spatial_score=0.1)
    res = EnsembleDetector().analyze(cover, "payload_clean")

    payload = res["branch_results"]["payload_structure"]
    assert payload["flagged"] is False and payload["evidence"] < PAYLOAD_EVIDENCE_THRESHOLD
    assert res["verdict_override"]["applied"] is False
    assert res["verdict"] == res["fusion"]["verdict"] == "CLEAN"


def test_override_never_lowers_or_restates_a_stego_verdict(fixed_branches):
    fixed_branches(spatial_score=0.99, classical="STEGO_DETECTED")
    res = EnsembleDetector().analyze(embed_sequential(COVER(), SCRIPT), "payload_already")

    assert res["branch_results"]["payload_structure"]["flagged"] is True
    assert res["fusion"]["verdict"] == res["verdict"] == "STEGO_DETECTED"
    assert res["verdict_override"]["applied"] is False


def test_uncertain_band_is_raised_too(fixed_branches):
    # 0.6 * 0.7 = 0.42 -> UNCERTAIN band.
    fixed_branches(spatial_score=0.7)
    res = EnsembleDetector().analyze(embed_sequential(COVER(), SCRIPT), "payload_uncertain")
    assert res["fusion"]["verdict"] == "UNCERTAIN"
    assert res["verdict"] == "STEGO_DETECTED"
    assert res["verdict_override"]["from_verdict"] == "UNCERTAIN"


def test_failing_payload_check_is_isolated(fixed_branches, monkeypatch):
    fixed_branches(spatial_score=0.1)

    def boom(image):
        raise RuntimeError("stream decode failed")
    monkeypatch.setattr(fusion, "analyze_prefix_lsb_text", boom)
    res = EnsembleDetector().analyze(embed_sequential(COVER(), ETH), "payload_fail")

    payload = res["branch_results"]["payload_structure"]
    assert payload["available"] is False and "stream decode failed" in payload["error"]
    assert res["verdict_override"]["applied"] is False
    # Documented change (decision policy): without the payload check, "no stego" is not
    # supported, so the policy abstains; the pre-policy rule said CLEAN.
    assert res["fusion"]["verdict"] == "CLEAN"
    assert res["verdict"] == "UNCERTAIN"
    assert res["decision"]["uncertainty_reasons"] == ["detector_unavailable"]
    assert res["decision"]["reasons"][0]["branch"] == "payload_structure"
    assert res["decision"]["legacy"]["verdict"] == "CLEAN"
    assert res["degraded"] is True
    assert any("payload-structure check failed" in w for w in res["warnings"])


def test_non_finite_evidence_is_treated_as_failure(fixed_branches, monkeypatch):
    fixed_branches(spatial_score=0.1)
    monkeypatch.setattr(fusion, "analyze_prefix_lsb_text",
                        lambda image: {"evidence": float("nan"), "score": 0.0, "best": None,
                                       "inspected_pixels": 0})
    res = EnsembleDetector().analyze(np.zeros((64, 64, 3), np.uint8), "payload_nan")
    assert res["branch_results"]["payload_structure"]["available"] is False
    assert res["verdict_override"]["applied"] is False


def test_not_applicable_to_jpeg_input():
    branch, fired, error = EnsembleDetector._run_payload_structure(
        embed_sequential(textured_cover(), ETH), is_jpeg=True)
    assert branch["applicable"] is False and fired is False and error is None


def test_score_definitions_document_the_branch():
    d = fusion.SCORE_DEFINITIONS["payload_structure"]
    assert "Not fused" in d["meaning"] and "not a general steganalysis method" in d["meaning"]


@pytest.mark.requires_dataset
@pytest.mark.skipif(not (os.path.isfile(ETH_IMAGE) and os.path.isfile(ETH_COVER)),
                    reason="dataset test images not present")
def test_real_ethereum_image_is_flagged_and_its_cover_is_not(fixed_branches):
    """A real dataset pair: the 45-byte ethereum payload that SRNet and RS both miss."""
    fixed_branches(spatial_score=0.1)
    stego = EnsembleDetector().analyze(ETH_IMAGE, "real_eth")
    cover = EnsembleDetector().analyze(ETH_COVER, "real_cover")

    assert stego["verdict"] == "STEGO_DETECTED" and stego["verdict_override"]["applied"] is True
    assert cover["verdict"] == "CLEAN" and cover["verdict_override"]["applied"] is False


def test_api_response_carries_branch_and_override(fixed_branches):
    from app.main import app
    fixed_branches(spatial_score=0.1)
    buf = io.BytesIO()
    Image.fromarray(embed_sequential(COVER(), ETH)).save(buf, format="PNG")
    r = TestClient(app).post("/analyse", files={"file": ("eth.png", buf.getvalue(), "image/png")})

    assert r.status_code == 200
    body = r.json()
    assert body["branch_results"]["payload_structure"]["flagged"] is True
    assert body["verdict"] == "STEGO_DETECTED"
    assert body["verdict_override"]["applied"] is True
    assert body["fusion"]["verdict"] == "CLEAN"
