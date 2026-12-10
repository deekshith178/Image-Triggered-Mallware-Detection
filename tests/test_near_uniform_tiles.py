"""
Near-uniform tiles are scored but cannot provide the image-level spatial score.

SRNet run2 scores any tile that is >= ~95% one colour about 0.81-0.82 (all-black 0.818),
with or without a short payload, and upscaled icons have whole black corner tiles. A
synthetic model that scores flat windows highest stands in for that bias, so these tests
need no checkpoint. Evidence: reports/near_uniform_tiles/.
"""
import io

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch import nn

from app import main
from app.ensemble import decision_policy as dp
from app.ensemble import fusion
from app.ensemble.fusion import EnsembleDetector
from app.explain import localization as loc
from app.spatial_dl import predict as spatial
from app.spatial_dl.dataset import tile_bounds_to_original, tile_windows_np
from app.spatial_dl.predict import (NEAR_UNIFORM_MIN_FRACTION, _to_tensor,
                                    dominant_colour_fraction, near_uniform_flags,
                                    predict_spatial_dl, select_scored_tile)


class FlatLovingNet(nn.Module):
    """Stego score falls with the window's spread: a uniform window scores highest."""
    in_channels = 3
    crop_mode = "topleft"
    gradcam_layer = "feat"

    def __init__(self, img_size=32):
        super().__init__()
        self.img_size = img_size
        self.feat = nn.Conv2d(3, 1, kernel_size=1, bias=False)
        nn.init.constant_(self.feat.weight, 1.0 / 3.0)
        self.eval()

    def forward(self, x):
        a = self.feat(x)
        s = 2.0 - 20.0 * a.std(dim=(1, 2, 3))
        return torch.stack((-s, s), dim=1)


def _install(monkeypatch, model):
    loader = lambda *a, **kw: (model, torch.device("cpu"), True)
    monkeypatch.setattr(spatial, "load_spatial_model", loader)
    monkeypatch.setattr(fusion, "load_spatial_model", loader)
    return model


@pytest.fixture
def flat_model(monkeypatch):
    return _install(monkeypatch, FlatLovingNet(32))


@pytest.fixture
def flat_model_256(monkeypatch, tmp_path):
    monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    return _install(monkeypatch, FlatLovingNet(256))


def textured(h, w, seed=0):
    return np.random.default_rng(seed).integers(100, 140, (h, w, 3), dtype=np.uint8)


def black_corner(size=32, seed=0):
    img = textured(2 * size, 2 * size, seed)
    img[:size, :size] = 0
    return img


def window_scores(model, img):
    with torch.no_grad():
        return [float(torch.softmax(model(_to_tensor(w)), 1)[0, 1])
                for w, _ in tile_windows_np(img, model.img_size)]


def png(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


# --- detection boundaries ---------------------------------------------------------------

def test_threshold_is_the_validated_value():
    assert NEAR_UNIFORM_MIN_FRACTION == 0.95


def _tile_with_fraction(n_other, side=20):
    t = np.zeros((side, side, 3), np.uint8)       # 400 pixels
    t.reshape(-1, 3)[:n_other] = (0, 0, 1)         # differs in one blue LSB only
    return t


@pytest.mark.parametrize("n_other,flagged", [(0, True), (19, True), (20, True), (21, False),
                                             (200, False)])
def test_boundary_is_inclusive(n_other, flagged):
    t = _tile_with_fraction(n_other)                # 20 / 400 = exactly 5% others -> 0.95
    assert dominant_colour_fraction(t) == pytest.approx(1 - n_other / 400)
    assert near_uniform_flags([(t, None)])[0] == [flagged]


def test_fraction_uses_exact_colour_across_channels():
    t = np.full((10, 10, 3), (10, 20, 30), np.uint8)
    assert dominant_colour_fraction(t) == 1.0
    t[0, :5] = (10, 20, 31)
    assert dominant_colour_fraction(t) == 0.95
    gray = np.zeros((10, 10), np.uint8); gray[0, 0] = 1
    assert dominant_colour_fraction(gray) == 0.99
    # The dominant colour need not be black.
    t = np.full((10, 10, 3), 200, np.uint8); t[:, 0] = 0
    assert dominant_colour_fraction(t) == 0.9


def test_switch_off_flags_nothing():
    flags, fractions = near_uniform_flags([(np.zeros((4, 4, 3), np.uint8), None)], None)
    assert flags == [False] and fractions == [1.0]


def test_selection_skips_excluded_and_takes_the_first_maximum():
    assert select_scored_tile([0.9, 0.5, 0.7, 0.7], [True, False, False, False]) == 2
    assert select_scored_tile([0.9, 0.5], [False, False]) == 0
    assert select_scored_tile([0.2, 0.9], [True, True]) is None


# --- partially uniform images -----------------------------------------------------------

def test_uniform_tile_cannot_win(flat_model):
    img = black_corner()
    expected = window_scores(flat_model, img)
    assert int(np.argmax(expected)) == 0  # the bias this guards against
    res = predict_spatial_dl(img)
    assert res["skipped_tiles"] == [{"index": 0, "dominant_fraction": 1.0, "reason": "near_uniform"}]
    assert res["winning_tile_index"] == 1 + int(np.argmax(expected[1:]))
    assert res["score"] == round(max(expected[1:]), 4)
    assert res["tile_scores"] == [round(s, 4) for s in expected]  # still reported
    assert res["aggregation"] == "max over non-uniform tiles"
    assert res["near_uniform_min_fraction"] == 0.95 and res["excluded_reason"] is None
    assert res["flagged"] == (res["score"] > 0.5)


def test_mostly_black_tile_is_skipped_too(flat_model):
    img = black_corner()
    img[0, :32] = 255  # 32 / 1024 pixels differ: 96.9% black
    res = predict_spatial_dl(img)
    assert [t["index"] for t in res["skipped_tiles"]] == [0]
    assert res["skipped_tiles"][0]["dominant_fraction"] == round(1 - 32 / 1024, 4)


def test_tile_below_the_fraction_stays_scored(flat_model):
    img = black_corner()
    img[:2, :32] = 1  # 64 / 1024 pixels with an LSB set: 93.75% black
    res = predict_spatial_dl(img)
    assert res["skipped_tiles"] == [] and res["winning_tile_index"] == 0


def test_switch_off_restores_plain_max(flat_model):
    img = black_corner()
    res = predict_spatial_dl(img, near_uniform_min_fraction=None)
    assert res["winning_tile_index"] == 0 and res["skipped_tiles"] == []
    assert res["score"] == round(max(window_scores(flat_model, img)), 4)
    assert res["aggregation"] == "max over tiles"


def test_single_crop_has_no_exclusion(flat_model):
    res = predict_spatial_dl(black_corner(), tiled=False)
    assert res["tiles_scored"] == 1 and res["skipped_tiles"] == []
    assert res["aggregation"] == "single crop" and res["score"] is not None


def test_undersized_input_skips_on_the_enlarged_grid(flat_model):
    img = textured(20, 70, 3); img[:, :35] = 0  # nearest-enlarged to 32 x 70 before tiling
    res = predict_spatial_dl(img)
    skipped = [t["index"] for t in res["skipped_tiles"]]
    assert skipped and res["winning_tile_index"] not in skipped
    box = res["winning_tile_original"]
    assert box["left"] + box["width"] <= 70 and box["top"] + box["height"] <= 20


# --- all-uniform images -----------------------------------------------------------------

@pytest.mark.parametrize("value", [0, 255, (0, 0, 255)])
def test_all_uniform_image_gives_no_spatial_score(flat_model, value):
    img = np.zeros((64, 96, 3), np.uint8); img[:] = value
    res = predict_spatial_dl(img)
    assert res["score"] is None and res["flagged"] is False
    assert res["winning_tile_index"] is None and res["winning_tile_original"] is None
    assert len(res["skipped_tiles"]) == res["tiles_scored"] == 6
    assert "near-uniform" in res["excluded_reason"]
    assert len(res["tile_scores"]) == 6  # scored and reported, just not used


def test_all_uniform_image_is_out_of_scope_not_a_failure(flat_model_256, monkeypatch):
    monkeypatch.setattr(EnsembleDetector, "current_policy", lambda self: (dp.DecisionPolicy(), None))
    res = EnsembleDetector().analyze(np.zeros((512, 512, 3), np.uint8), "flat")
    branch = res["branch_results"]["spatial_dl"]
    assert branch["score"] is None and branch["available"] is False
    assert branch["not_applicable"] is True and "error" not in branch
    assert "near-uniform" in branch["excluded_reason"] and len(branch["skipped_tiles"]) == 4
    assert res["fusion"]["components"]  # fused from the remaining branches
    d = res["decision"]
    assert res["verdict"] == "UNCERTAIN"
    codes = [(r["code"], r.get("check")) for r in d["reasons"]]
    assert ("unsupported_input", "uniform_tiles") in codes
    assert "detector_unavailable" not in [c for c, _ in codes]
    assert d["input_checks"]["uniform_tiles"]["all_tiles_uniform"] is True
    assert not any("Spatial branch failed" in w or "checkpoint" in w for w in res.get("warnings", []))
    assert res["explanation"]["status"] == "not_applicable"


def test_all_uniform_image_with_text_payload_is_still_stego(flat_model_256, monkeypatch):
    monkeypatch.setattr(EnsembleDetector, "current_policy", lambda self: (dp.DecisionPolicy(), None))
    img = np.zeros((512, 512, 3), np.uint8)
    bits = np.unpackbits(np.frombuffer(b"<script>alert(document.cookie)</script>" * 4, np.uint8))
    img.reshape(-1)[:bits.size] |= bits  # sequential LSBs from (0, 0); tile stays 99%+ black
    res = EnsembleDetector().analyze(img, "flat_payload")
    assert res["branch_results"]["spatial_dl"]["score"] is None
    assert res["verdict"] == "STEGO_DETECTED" and res["decision"]["rule"] == "payload_override"


def test_decide_uniform_reason_and_legacy():
    common = dict(confidence=0.0, branch_scores={"classical": 0.0, "spatial_dl": None, "jpeg_dl": None},
                  payload={"applicable": True, "evidence": 0.0, "error": None},
                  image_size={"height": 512, "width": 512}, spatial_not_applicable="every tile flat")
    d = dp.decide(dp.DecisionPolicy(), **common)
    assert d["verdict"] == "UNCERTAIN"
    assert [r["code"] for r in d["reasons"]] == ["unsupported_input"]
    assert d["reasons"][0]["branch"] == "spatial_dl" and d["reasons"][0]["blocking"]
    # A policy without input-scope abstention falls back to the missing-detector reason.
    d = dp.decide(dp.DecisionPolicy(abstain_on_unsupported_input=False), **common)
    assert [r["code"] for r in d["reasons"]] == ["detector_unavailable"]
    # The legacy rule has neither and decides on the remaining score.
    assert dp.decide(dp.legacy_policy(), **common)["verdict"] == "CLEAN"
    # A real spatial score wins over a stale marker.
    d = dp.decide(dp.DecisionPolicy(), **{**common, "branch_scores": {
        "classical": 0.0, "spatial_dl": 0.3, "jpeg_dl": None}})
    assert d["input_checks"]["uniform_tiles"]["all_tiles_uniform"] is False


# --- Grad-CAM / localization consistency --------------------------------------------------

def test_localization_highlights_the_scored_tile(flat_model):
    img = black_corner()
    res = loc.localize_regions(flat_model, img)
    pred = predict_spatial_dl(img)
    assert res["highest_score_tile_index"] == pred["winning_tile_index"]
    assert res["image_score"] == pred["score"]
    assert [t["near_uniform"] for t in res["tiles"]] == [True, False, False, False]
    win = res["tiles"][pred["winning_tile_index"]]
    assert win["box"] == pred["winning_tile_original"] and win["is_highest_score"]


def test_localization_of_an_all_uniform_image_has_no_highest_tile(flat_model):
    res = loc.localize_regions(flat_model, np.zeros((64, 64, 3), np.uint8))
    assert res["highest_score_tile_index"] is None and res["image_score"] is None
    assert not any(t["is_highest_score"] for t in res["tiles"])


def test_gradcam_explains_the_scored_tile(flat_model_256):
    img = textured(512, 512, 1)
    img[:256, :256] = 0
    res = EnsembleDetector().analyze(img, "corner")
    branch = res["branch_results"]["spatial_dl"]
    assert [t["index"] for t in branch["skipped_tiles"]] == [0]
    assert branch["score"] < max(branch["tile_scores"])
    idx = max((i for i in range(4) if i != 0), key=lambda i: branch["tile_scores"][i])
    assert branch["score"] == branch["tile_scores"][idx]
    assert branch["winning_tile_original"] == tile_bounds_to_original(
        tile_windows_np(img, 256)[idx][1], 512, 512)
    assert res["explanation"]["tile_original"] == branch["winning_tile_original"]
    assert res["explanation"]["score_consistent"] is True


# --- API and tools ----------------------------------------------------------------------

def test_api_reports_skipped_tiles(flat_model_256):
    img = textured(512, 512, 2); img[256:, 256:] = (0, 0, 255)
    body = TestClient(main.app).post("/analyze", files={"file": ("x.png", png(img), "image/png")}).json()
    spatial_branch = body["branch_results"]["spatial_dl"]
    assert spatial_branch["skipped_tiles"] == [{"index": 3, "dominant_fraction": 1.0,
                                                "reason": "near_uniform"}]
    assert spatial_branch["near_uniform_min_fraction"] == 0.95
    assert spatial_branch["aggregation"] == "max over non-uniform tiles"
    assert body["decision"]["input_checks"]["uniform_tiles"] == {"all_tiles_uniform": False}


def test_extraction_records_skipped_tiles(flat_model):
    from tools.extract_decision_components import PART_COLUMNS, extract_row
    row = extract_row(black_corner(), ["spatial"], "unused")
    assert row["spatial_tiles_skipped"] == 1 and row["spatial_tiles"] == 4
    assert row["spatial_not_applicable"] == "" and row["spatial_score"] is not None
    row = extract_row(np.zeros((64, 64, 3), np.uint8), ["spatial"], "unused")
    assert row["spatial_score"] is None and "near-uniform" in row["spatial_not_applicable"]
    assert row["spatial_error"] == "" and set(row) <= set(PART_COLUMNS["spatial"])


def test_localize_endpoint_marks_near_uniform_tiles(flat_model):
    client = TestClient(main.app)
    body = client.post("/localize", files={"file": ("x.png", png(black_corner()), "image/png")}).json()
    assert [t["near_uniform"] for t in body["tiles"]] == [True, False, False, False]
    assert body["highest_score_tile_index"] != 0 and any("near-uniform" in n for n in body["notes"])
    body = client.post("/localize", files={"file": ("x.png", png(np.zeros((64, 64, 3), np.uint8)),
                                                    "image/png")}).json()
    assert body["highest_score_tile_index"] is None and body["spatial_score"] is None
    assert any("no highest-scoring tile" in n for n in body["notes"])
