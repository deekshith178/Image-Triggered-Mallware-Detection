"""
Experimental suspicious-region localization (app/explain/localization.py, POST /localize).

Most tests use a tiny CNN so they run without the real checkpoint: heatmap dimensions,
tile coverage and boundaries, the mapping of undersized (nearest-enlarged) images back to
original pixels, heatmap downscaling, batching, and every error path. Tests marked
`requires_checkpoint` check that the per-tile scores reproduce the analysis' tile scores
with the real SRNet checkpoint.
"""

import base64
import io
import json
import os

import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.ensemble import fusion
from app.explain import localization as loc
from app.explain.gradcam import GradCAM
from app.spatial_dl.dataset import tile_bounds_to_original, tile_windows_np
from app.spatial_dl.predict import _to_tensor

client = TestClient(main.app)
CHECKPOINT = os.path.join(main.PROJECT_ROOT, main.detector.spatial_model_path)
_skip_without_model = pytest.mark.skipif(
    not os.path.isfile(CHECKPOINT),
    reason="no spatial checkpoint (models/spatial_srnet.pt is not in Git; see docs/reproducibility.md)")


def needs_model(test):
    return pytest.mark.requires_checkpoint(_skip_without_model(test))


class TinyNet(nn.Module):
    """Small two-class CNN with BatchNorm (eval mode) and a spatial Grad-CAM layer."""

    gradcam_layer = "features"

    def __init__(self, img_size=32, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.img_size = img_size
        self.in_channels = 3
        self.features = nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.BatchNorm2d(6),
                                      nn.ReLU(), nn.AvgPool2d(2))
        self.head = nn.Linear(6, 2)
        with torch.no_grad():  # non-trivial running statistics, so eval-mode BN matters
            self.features[1].running_mean.uniform_(-0.2, 0.2)
            self.features[1].running_var.uniform_(0.5, 1.5)
        self.eval()

    def forward(self, x):
        return self.head(self.features(x).mean(dim=(2, 3)))


class NoLayerNet(nn.Module):
    img_size = 32

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 2)

    def forward(self, x):
        return self.fc(x.mean(dim=(2, 3)))


class FlatLayerNet(NoLayerNet):
    """Its Grad-CAM layer has no spatial extent."""
    gradcam_layer = "fc"


class IdentityCAM:
    """Stand-in for GradCAM whose map is the window's red channel at full resolution."""

    def __init__(self, model, layer):
        self.model = model

    def raw_cams(self, batch, target="logit_margin"):
        return batch[:, 0].numpy().astype(np.float32), torch.zeros(batch.shape[0], 2)


def rgb(h, w, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def decode_data_png(url):
    assert url.startswith("data:image/png;base64,")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


SIZES = [(64, 64), (70, 100), (32, 33), (20, 50), (20, 100), (100, 7), (1, 1)]


# --- heatmap dimensions, tile boundaries, coordinate mapping ------------------------------

@pytest.mark.parametrize("h,w", SIZES)
def test_heatmap_matches_the_original_image_size(h, w):
    res = loc.localize_regions(TinyNet(), rgb(h, w))
    assert res["heatmap"].shape == (h, w)
    assert res["heatmap"].dtype == np.float32
    assert 0.0 <= res["heatmap"].min() and res["heatmap"].max() <= 1.0
    if res["status"] == "generated":
        assert res["heatmap"].max() == pytest.approx(1.0)
    assert res["image_size"] == {"height": h, "width": w}


@pytest.mark.parametrize("h,w", SIZES)
def test_tiles_are_the_scoring_grid_and_cover_the_image(h, w):
    img = rgb(h, w)
    res = loc.localize_regions(TinyNet(), img)
    windows = tile_windows_np(img, 32)
    assert len(res["tiles"]) == len(windows)
    covered = np.zeros((h, w), dtype=bool)
    for tile, (_, bounds) in zip(res["tiles"], windows):
        box = tile["box"]
        assert tile["box_scored"] == bounds
        assert box == tile_bounds_to_original(bounds, h, w)
        assert box["coordinate_space"] == "original"
        assert 0 <= box["top"] and box["top"] + box["height"] <= h
        assert 0 <= box["left"] and box["left"] + box["width"] <= w
        covered[box["top"]:box["top"] + box["height"], box["left"]:box["left"] + box["width"]] = True
    assert covered.all()
    assert res["grid"]["rows"] * res["grid"]["cols"] == len(windows)
    assert {(t["row"], t["col"]) for t in res["tiles"]} == {
        (r, c) for r in range(res["grid"]["rows"]) for c in range(res["grid"]["cols"])}


def test_last_row_and_column_are_shifted_back_to_the_edge():
    res = loc.localize_regions(TinyNet(), rgb(70, 100))
    boxes = [t["box"] for t in res["tiles"]]
    assert res["grid"] == {"rows": 3, "cols": 4}
    assert sorted({b["top"] for b in boxes}) == [0, 32, 70 - 32]
    assert sorted({b["left"] for b in boxes}) == [0, 32, 64, 100 - 32]
    assert all(b["width"] == b["height"] == 32 for b in boxes)
    assert res["coordinate_space"] == "input"


@pytest.mark.parametrize("h,w", SIZES)
def test_heatmap_pixels_land_on_the_pixels_they_came_from(monkeypatch, h, w):
    # With a CAM equal to the window's red channel, every tile pastes back exactly the
    # original red channel, so the whole-image map must equal it pixel for pixel. This holds
    # for overlapping edge tiles (max of equal values) and, through the exact inverse of the
    # nearest-neighbour enlargement, for images smaller than one tile.
    monkeypatch.setattr(loc, "GradCAM", IdentityCAM)
    img = rgb(h, w, seed=3)
    img[0, 0, 0] = 255  # a known maximum
    res = loc.localize_regions(TinyNet(), img)
    np.testing.assert_allclose(res["heatmap"], img[..., 0] / 255.0, atol=1e-6)


def test_hot_region_in_the_image_is_where_the_map_peaks(monkeypatch):
    monkeypatch.setattr(loc, "GradCAM", IdentityCAM)
    img = np.zeros((96, 130, 3), dtype=np.uint8)
    img[50:60, 100:110, 0] = 200  # inside the shifted last column of tiles
    heat = loc.localize_regions(TinyNet(), img)["heatmap"]
    ys, xs = np.nonzero(heat == heat.max())
    assert ys.min() >= 50 and ys.max() < 60 and xs.min() >= 100 and xs.max() < 110


def test_expanded_to_original_inverts_nearest_enlargement():
    src = np.random.default_rng(1).random((13, 37)).astype(np.float32)
    big = np.array(Image.fromarray(src).resize((64, 64), Image.Resampling.NEAREST))
    np.testing.assert_array_equal(loc.expanded_to_original(big, 13, 37), src)
    same = np.ones((5, 6), dtype=np.float32)
    assert loc.expanded_to_original(same, 5, 6) is same


def test_undersized_image_is_flagged_and_noted():
    res = loc.localize_regions(TinyNet(), rgb(20, 100))
    assert res["coordinate_space"] == "nearest_expanded"
    body = loc.localization_response(res)
    assert body["coordinate_space"] == "original" and body["scored_on"] == "nearest_expanded"
    assert any("nearest-neighbour" in n for n in body["notes"])


# --- scores and batching ------------------------------------------------------------------

def test_tile_scores_are_the_models_window_scores():
    model, img = TinyNet(), rgb(64, 96, seed=5)
    res = loc.localize_regions(model, img)
    with torch.no_grad():
        expected = [float(torch.softmax(model(_to_tensor(w)), 1)[0, 1]) for w, _ in tile_windows_np(img, 32)]
    assert [t["score"] for t in res["tiles"]] == [round(s, 4) for s in expected]
    best = int(np.argmax(expected))
    assert res["highest_score_tile_index"] == best
    assert [t["is_highest_score"] for t in res["tiles"]].count(True) == 1
    assert res["image_score"] == round(expected[best], 4)


@pytest.mark.parametrize("batch_size", [1, 2, 5, 64])
def test_batch_size_does_not_change_the_result(batch_size):
    img = rgb(64, 96, seed=6)
    ref = loc.localize_regions(TinyNet(), img, batch_size=3)
    res = loc.localize_regions(TinyNet(), img, batch_size=batch_size)
    np.testing.assert_allclose(res["heatmap"], ref["heatmap"], atol=1e-5)
    assert [t["score"] for t in res["tiles"]] == [t["score"] for t in ref["tiles"]]


def test_batched_raw_cams_match_single_window_gradcam():
    model = TinyNet()
    windows = [_to_tensor(w) for w, _ in tile_windows_np(rgb(64, 64, seed=7), 32)]
    cams, logits = GradCAM(model, model.features).raw_cams(torch.cat(windows))
    for i, window in enumerate(windows):
        single = GradCAM(model, model.features)
        one, one_logits = single.raw_cams(window)
        np.testing.assert_allclose(cams[i], one[0], rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(logits[i], one_logits[0])
        # The existing single-window path normalises by the same raw maximum.
        single.generate_heatmap(window, target="logit_margin")
        assert single.raw_cam_max == pytest.approx(float(one.max()), rel=1e-4)
    assert not model.features._forward_hooks and not model.features._backward_hooks


def test_relative_peaks_use_the_image_scale(monkeypatch):
    monkeypatch.setattr(loc, "GradCAM", IdentityCAM)
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[0:32, 0:32, 0] = 200
    img[40:64, 40:64, 0] = 100
    peaks = {(t["row"], t["col"]): t["relative_peak"] for t in loc.localize_regions(TinyNet(), img)["tiles"]}
    assert peaks == {(0, 0): 1.0, (0, 1): 0.0, (1, 0): 0.0, (1, 1): 0.5}


def test_empty_map_is_reported(monkeypatch):
    class ZeroCAM(IdentityCAM):
        def raw_cams(self, batch, target="logit_margin"):
            return np.zeros((batch.shape[0], 4, 4), dtype=np.float32), torch.zeros(batch.shape[0], 2)
    monkeypatch.setattr(loc, "GradCAM", ZeroCAM)
    res = loc.localize_regions(TinyNet(), rgb(40, 40))
    assert res["status"] == "empty" and not res["heatmap"].any()
    assert all(t["relative_peak"] == 0.0 for t in res["tiles"])
    assert any("empty" in n for n in loc.localization_response(res)["notes"])


# --- errors -------------------------------------------------------------------------------

def test_missing_gradcam_layer_is_unsupported():
    with pytest.raises(loc.LocalizationUnavailable) as e:
        loc.localize_regions(NoLayerNet(), rgb(64, 64))
    assert e.value.status_code == 422 and "not supported" in e.value.detail


def test_layer_without_spatial_extent_is_unsupported():
    with pytest.raises(loc.LocalizationUnavailable) as e:
        loc.localize_regions(FlatLayerNet(), rgb(64, 64))
    assert e.value.status_code == 422 and "spatial" in e.value.detail


def test_too_many_tiles_is_refused_before_any_inference(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("Grad-CAM must not run")
    monkeypatch.setattr(loc, "GradCAM", fail)
    with pytest.raises(loc.LocalizationUnavailable) as e:
        loc.localize_regions(TinyNet(), rgb(96, 96), max_tiles=8)
    assert e.value.status_code == 422 and "9 model tiles" in e.value.detail


@pytest.mark.parametrize("bad", [np.zeros((8, 8), np.uint8), np.zeros((8, 8, 4), np.uint8),
                                 np.zeros((8, 8, 3), np.float32)])
def test_wrong_array_shape_or_type_is_rejected(bad):
    with pytest.raises(ValueError):
        loc.localize_regions(TinyNet(), bad)


# --- response -----------------------------------------------------------------------------

def test_response_is_json_ready_and_has_no_verdict():
    body = loc.localization_response(loc.localize_regions(TinyNet(), rgb(64, 80)))
    json.dumps(body)
    assert "heatmap" not in body and "verdict" not in body and "confidence" not in body
    assert body["experimental"] is True
    assert body["coordinate_space"] == "original"
    heat = decode_data_png(body["heatmap_b64"])
    assert heat.mode == "RGBA" and heat.size == (80, 64)
    assert body["heatmap_size"] == {"height": 64, "width": 80}
    assert "not a map of hidden data" in body["caveat"]
    assert "Qualitative only" in body["evaluation"]


def test_large_heatmap_is_downscaled_with_the_aspect_ratio(monkeypatch):
    monkeypatch.setattr(loc, "MAX_HEATMAP_SIDE", 50)
    body = loc.localization_response(loc.localize_regions(TinyNet(), rgb(64, 200)))
    assert body["heatmap_size"] == {"height": 16, "width": 50}
    assert decode_data_png(body["heatmap_b64"]).size == (50, 16)
    assert body["image_size"] == {"height": 64, "width": 200}  # boxes stay in original pixels


def test_jpeg_input_is_noted():
    body = loc.localization_response(loc.localize_regions(TinyNet(), rgb(40, 40)), is_jpeg=True)
    assert any("JPEG" in n for n in body["notes"])


# --- API ----------------------------------------------------------------------------------

def localize(data, name="x.png", ctype="image/png"):
    return client.post("/localize", files={"file": (name, data, ctype)})


@pytest.fixture
def tiny_model(monkeypatch):
    model = TinyNet()
    monkeypatch.setattr(fusion, "load_spatial_model", lambda *a, **k: (model, torch.device("cpu"), True))
    return model


def test_endpoint_returns_a_region_map(tiny_model):
    res = localize(png_bytes(rgb(64, 80)))
    assert res.status_code == 200
    assert res.headers["cache-control"] == "no-store"
    body = res.json()
    assert body["image_size"] == {"height": 64, "width": 80}
    assert len(body["tiles"]) == 2 * 3
    assert decode_data_png(body["heatmap_b64"]).size == (80, 64)
    assert "verdict" not in body


def test_endpoint_writes_nothing_to_disk(tiny_model):
    os.makedirs(main.EXPLAIN_DIR, exist_ok=True)
    before = set(os.listdir(main.EXPLAIN_DIR))
    assert localize(png_bytes(rgb(40, 40))).status_code == 200
    assert set(os.listdir(main.EXPLAIN_DIR)) == before


def test_missing_checkpoint_is_503(monkeypatch):
    monkeypatch.setattr(fusion, "load_spatial_model", lambda *a, **k: (None, None, False))
    res = localize(png_bytes(rgb(64, 64)))
    assert res.status_code == 503 and "No trained spatial checkpoint" in res.json()["detail"]


def test_unsupported_architecture_is_422(monkeypatch):
    monkeypatch.setattr(fusion, "load_spatial_model", lambda *a, **k: (NoLayerNet(), "cpu", True))
    res = localize(png_bytes(rgb(64, 64)))
    assert res.status_code == 422 and "not supported" in res.json()["detail"]


def test_tile_cap_is_422(tiny_model, monkeypatch):
    monkeypatch.setattr(loc, "MAX_LOCALIZATION_TILES", 4)
    res = localize(png_bytes(rgb(96, 96)))
    assert res.status_code == 422
    assert "limited to 4 tiles" in res.json()["detail"]


def test_internal_error_hides_details(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError(f"secret at {main.PROJECT_ROOT}\\models")
    monkeypatch.setattr(main.detector, "localize", boom)
    res = localize(png_bytes(rgb(64, 64)))
    assert res.status_code == 500
    assert "secret" not in res.text and main.PROJECT_ROOT not in res.text


@pytest.mark.parametrize("data,name,ctype,status", [
    (b"", "e.png", "image/png", 400),
    (b"\x89PNG\r\n\x1a\n" + b"junk" * 10, "bad.png", "image/png", 400),
    (b"<svg/>", "x.png", "image/svg+xml", 415),
])
def test_invalid_uploads_rejected(data, name, ctype, status):
    assert localize(data, name=name, ctype=ctype).status_code == status


def test_oversized_upload_rejected(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)
    assert localize(png_bytes(rgb(128, 128))).status_code == 413


def test_localize_is_a_size_limited_upload_path():
    assert "/localize" in main.UPLOAD_PATHS


# --- real checkpoint ----------------------------------------------------------------------

@needs_model
def test_real_model_tile_scores_reproduce_the_analysis():
    data = png_bytes(rgb(512, 600, seed=11))
    analysis = client.post("/analyze", files={"file": ("x.png", data, "image/png")}).json()
    spatial = analysis["branch_results"]["spatial_dl"]
    body = localize(data).json()
    assert [t["score"] for t in body["tiles"]] == pytest.approx(spatial["tile_scores"], abs=1e-3)
    assert body["spatial_score"] == pytest.approx(spatial["score"], abs=1e-3)
    best = body["tiles"][body["highest_score_tile_index"]]["box"]
    assert {k: best[k] for k in ("top", "left", "height", "width")} == {
        k: spatial["winning_tile_original"][k] for k in ("top", "left", "height", "width")}
    assert body["model"] == "SRNet" and body["target_layer"] == "layer11"
    assert decode_data_png(body["heatmap_b64"]).size == (600, 512)
    # Localization stays out of the classification response.
    assert "localization" not in analysis and "tiles" not in analysis["explanation"]


@needs_model
def test_real_model_handles_an_undersized_image():
    body = localize(png_bytes(rgb(100, 300, seed=12))).json()
    assert body["scored_on"] == "nearest_expanded"
    assert body["image_size"] == {"height": 100, "width": 300}
    assert decode_data_png(body["heatmap_b64"]).size == (300, 100)
    for tile in body["tiles"]:
        b = tile["box"]
        assert b["top"] + b["height"] <= 100 and b["left"] + b["width"] <= 300
