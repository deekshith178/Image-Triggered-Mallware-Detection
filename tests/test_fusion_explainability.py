"""
Ensemble aggregation, missing-detector handling, tile geometry and Grad-CAM alignment.

Synthetic models only: no checkpoint or dataset is needed, so these run anywhere.
"""
import base64
import io
import math

import numpy as np
import pytest
import torch
from PIL import Image

from app.ensemble import fusion
from app.ensemble.fusion import (CLASSICAL_VOTE, FUSION_WEIGHTS, FUSION_WEIGHTS_JPEG,
                                 STEGO_THRESHOLD, UNCERTAIN_THRESHOLD, EnsembleDetector,
                                 NoValidDetectorError, fuse_scores, verdict_for)
from app.explain.gradcam import (GradCAM, GradCAMUnsupported, generate_gradcam_overlay,
                                 heatmap_to_rgba, resolve_gradcam_layer)
from app.spatial_dl import predict as spatial
from app.spatial_dl.dataset import tile_bounds_to_original, tile_windows_np
from app.spatial_dl.model import SRNet, ZhuNet


@pytest.fixture(autouse=True)
def _score_flat_synthetic_tiles(monkeypatch):
    """These tests check tile geometry and Grad-CAM alignment on flat synthetic images, whose
    tiles the near-uniform rule would skip (tests/test_near_uniform_tiles.py covers that)."""
    monkeypatch.setattr(spatial, "NEAR_UNIFORM_MIN_FRACTION", None)


# --- Synthetic models ------------------------------------------------------------------------

class BlobNet(torch.nn.Module):
    """
    Differentiable stand-in whose stego evidence is the energy of a 1x1-conv feature map.

    Grad-CAM over `feat` is then proportional to the feature map itself, so the heatmap
    peak must sit exactly on the bright blob — any misalignment comes from the pipeline.
    """
    in_channels = 3
    img_size = 256
    crop_mode = 'topleft'
    gradcam_layer = 'feat'

    def __init__(self):
        super().__init__()
        self.feat = torch.nn.Conv2d(3, 1, kernel_size=1, bias=False)
        torch.nn.init.constant_(self.feat.weight, 1.0 / 3.0)

    def forward(self, x):
        a = self.feat(x)
        s = (a ** 2).mean(dim=(1, 2, 3)) * 50.0
        return torch.stack((-s, s), dim=1)


class NoConvNet(torch.nn.Module):
    """A model with no registered/known convolutional layer."""
    in_channels = 3
    img_size = 256
    crop_mode = 'topleft'

    def __init__(self):
        super().__init__()
        self.head = torch.nn.Linear(3, 2)

    def forward(self, x):
        return self.head(x.mean(dim=(2, 3)))


class PooledLayerNet(NoConvNet):
    """Registered layer exists but its output is already pooled (no spatial extent)."""
    gradcam_layer = 'head'


class NaNNet(BlobNet):
    def forward(self, x):
        return torch.full((x.shape[0], 2), float('nan')) + 0 * super().forward(x)


def _use_model(monkeypatch, model, tmp_path, classical=None):
    loader = lambda *a, **kw: (model, torch.device('cpu'), True)
    monkeypatch.setattr(spatial, 'load_spatial_model', loader)
    monkeypatch.setattr(fusion, 'load_spatial_model', loader)
    monkeypatch.setattr(fusion, 'EXPLAIN_DIR', str(tmp_path))
    if classical is not None:
        monkeypatch.setattr(fusion, 'analyze_classical', classical)


def _clean_classical(image):
    return {'consensus_verdict': 'CLEAN',
            'rs_analysis': {'method': 'rs_analysis', 'estimated_payload': 0.0, 'flagged': False}}


def _decode_png(data_url):
    raw = base64.b64decode(data_url.split(',', 1)[1])
    return np.array(Image.open(io.BytesIO(raw)))


# --- Configuration is not silently changed ---------------------------------------------------

def test_fusion_configuration_matches_documented_values():
    """Weights/thresholds are the 2026-10-07 calibration; changing them needs a measurement."""
    assert FUSION_WEIGHTS == {"spatial_dl": 0.60, "classical": 0.40}
    assert FUSION_WEIGHTS_JPEG == {"spatial_dl": 0.45, "jpeg_dl": 0.35, "classical": 0.20}
    assert (STEGO_THRESHOLD, UNCERTAIN_THRESHOLD) == (0.55, 0.35)
    assert CLASSICAL_VOTE == {"STEGO_DETECTED": 1.0, "UNCERTAIN": 0.5, "CLEAN": 0.0}


# --- Score aggregation ----------------------------------------------------------------------

def test_weighted_mean_and_contributions():
    fused = fuse_scores({"classical": 1.0, "spatial_dl": 0.5066}, FUSION_WEIGHTS)
    assert fused["confidence"] == pytest.approx(0.4 * 1.0 + 0.6 * 0.5066, abs=1e-4)
    assert fused["verdict"] == "STEGO_DETECTED"
    comps = {c["branch"]: c for c in fused["components"]}
    assert comps["classical"]["contribution"] == pytest.approx(0.4)
    assert comps["spatial_dl"]["contribution"] == pytest.approx(0.304, abs=1e-4)
    assert sum(c["contribution"] for c in fused["components"]) == pytest.approx(
        fused["confidence"], abs=1e-3)


def test_missing_branch_renormalises_remaining_weights():
    fused = fuse_scores({"classical": 0.5, "spatial_dl": None}, FUSION_WEIGHTS,
                        {"spatial_dl": "no trained spatial checkpoint"})
    assert fused["fusion_weights"] == {"classical": 1.0}
    assert fused["confidence"] == 0.5
    spatial_entry = next(c for c in fused["components"] if c["branch"] == "spatial_dl")
    assert spatial_entry["included"] is False
    assert spatial_entry["weight"] == 0.0 and spatial_entry["contribution"] == 0.0
    assert spatial_entry["reason"] == "no trained spatial checkpoint"


def test_jpeg_weight_set_renormalises_over_available_branches():
    fused = fuse_scores({"classical": 1.0, "spatial_dl": None, "jpeg_dl": 0.8},
                        FUSION_WEIGHTS_JPEG)
    assert fused["fusion_weights"]["jpeg_dl"] == pytest.approx(0.35 / 0.55, abs=1e-4)
    assert sum(fused["fusion_weights"].values()) == pytest.approx(1.0, abs=1e-3)


@pytest.mark.parametrize("bad", [float('nan'), float('inf'), -0.1, 1.5, "abc", True, None])
def test_invalid_scores_are_excluded_not_fused(bad):
    fused = fuse_scores({"classical": 0.0, "spatial_dl": bad}, FUSION_WEIGHTS)
    assert "spatial_dl" not in fused["fusion_weights"]
    assert fused["confidence"] == 0.0 and math.isfinite(fused["confidence"])
    entry = next(c for c in fused["components"] if c["branch"] == "spatial_dl")
    assert entry["included"] is False and entry["reason"]


def test_no_usable_branch_raises():
    with pytest.raises(NoValidDetectorError):
        fuse_scores({"classical": None, "spatial_dl": float('nan')}, FUSION_WEIGHTS)


@pytest.mark.parametrize("weights", [{"classical": 0}, {"classical": -1}, {"classical": float('nan')}])
def test_invalid_weights_rejected(weights):
    with pytest.raises(ValueError):
        fuse_scores({"classical": 1.0}, weights)


@pytest.mark.parametrize("conf,verdict", [(0.55, "STEGO_DETECTED"), (0.5499, "UNCERTAIN"),
                                          (0.35, "UNCERTAIN"), (0.3499, "CLEAN")])
def test_verdict_bands(conf, verdict):
    assert verdict_for(conf) == verdict


def test_verdict_uses_reported_rounded_confidence():
    """0.549996 is reported as 0.55, so it must be STEGO_DETECTED, not UNCERTAIN."""
    fused = fuse_scores({"classical": 0.549996}, {"classical": 1.0})
    assert fused["confidence"] == 0.55
    assert fused["verdict"] == "STEGO_DETECTED"


# --- Missing / failing detectors inside the ensemble -----------------------------------------

def test_failing_spatial_branch_is_excluded(monkeypatch, tmp_path):
    def boom(*a, **kw):
        raise RuntimeError("checkpoint is corrupt")
    monkeypatch.setattr(fusion, 'predict_spatial_dl', boom)
    monkeypatch.setattr(fusion, 'analyze_classical', _clean_classical)
    monkeypatch.setattr(fusion, 'EXPLAIN_DIR', str(tmp_path))

    res = EnsembleDetector().analyze(np.zeros((64, 64, 3), np.uint8), 'spatial_fail')
    assert res["degraded"] is True
    assert res["fusion_weights"] == {"classical": 1.0}
    assert res["branch_results"]["spatial_dl"]["available"] is False
    assert "corrupt" in res["branch_results"]["spatial_dl"]["error"]
    assert any("Spatial branch failed" in w for w in res["warnings"])
    assert res["explanation"]["gradcam_b64"] == ""


def test_non_finite_spatial_score_is_excluded(monkeypatch, tmp_path):
    _use_model(monkeypatch, NaNNet(), tmp_path, _clean_classical)
    with pytest.raises(ValueError):
        spatial.predict_spatial_dl(np.zeros((64, 64, 3), np.uint8))
    res = EnsembleDetector().analyze(np.zeros((64, 64, 3), np.uint8), 'nan_case')
    assert "spatial_dl" not in res["fusion_weights"]
    assert math.isfinite(res["confidence"])
    assert res["degraded"] is True


def test_failing_classical_branch_is_excluded(monkeypatch, tmp_path):
    def boom(image):
        raise ValueError("bad plane")
    _use_model(monkeypatch, BlobNet(), tmp_path, boom)
    res = EnsembleDetector().analyze(np.zeros((64, 64, 3), np.uint8), 'classical_fail')
    classical = res["branch_results"]["classical"]
    assert classical["available"] is False and "estimated_payload" not in classical
    assert res["fusion_weights"] == {"spatial_dl": 1.0}
    assert res["degraded"] is True


def test_all_branches_failing_raises(monkeypatch, tmp_path):
    def boom(*a, **kw):
        raise RuntimeError("down")
    monkeypatch.setattr(fusion, 'predict_spatial_dl', boom)
    monkeypatch.setattr(fusion, 'analyze_classical', boom)
    with pytest.raises(NoValidDetectorError):
        EnsembleDetector().analyze(np.zeros((32, 32, 3), np.uint8), 'all_fail')


def test_response_exposes_every_branch_contribution(monkeypatch, tmp_path):
    _use_model(monkeypatch, BlobNet(), tmp_path, _clean_classical)
    res = EnsembleDetector().analyze(np.zeros((256, 256, 3), np.uint8), 'contrib')
    comps = {c["branch"]: c for c in res["fusion"]["components"]}
    assert set(comps) == {"classical", "spatial_dl", "jpeg_dl"}
    assert comps["jpeg_dl"]["included"] is False
    for name, w in res["fusion_weights"].items():
        assert comps[name]["weight"] == w
        assert comps[name]["contribution"] == pytest.approx(w * comps[name]["score"], abs=1e-4)
    assert res["fusion"]["base_weights"] == FUSION_WEIGHTS
    # payload_structure is documented next to the fused branches but is not a component.
    assert set(res["fusion"]["score_definitions"]) == {"classical", "spatial_dl", "jpeg_dl",
                                                       "payload_structure"}


# --- Image dimensions and tile boundaries ----------------------------------------------------

@pytest.mark.parametrize("h,w", [(512, 512), (300, 310), (256, 256), (257, 600), (100, 300),
                                 (300, 100), (1, 1)])
def test_tiles_cover_image_and_stay_in_bounds(h, w):
    img = np.zeros((h, w, 3), np.uint8)
    covered = np.zeros((h, w), bool)
    for tile, bounds in tile_windows_np(img, 256):
        assert tile.shape == (256, 256, 3)
        box = tile_bounds_to_original(bounds, h, w)
        assert 0 <= box["top"] and box["top"] + box["height"] <= h
        assert 0 <= box["left"] and box["left"] + box["width"] <= w
        covered[box["top"]:box["top"] + box["height"], box["left"]:box["left"] + box["width"]] = True
    assert covered.all(), "every pixel must be inside at least one scored tile"


@pytest.mark.parametrize("h,w", [(100, 300), (300, 100), (40, 250), (1, 1), (255, 255)])
def test_expanded_tile_maps_to_exact_original_pixels(h, w):
    """Encode (row, col) into the pixels and check the tile contains exactly the mapped box."""
    rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    img = np.stack([rows // 256, rows % 256, cols % 256], axis=-1).astype(np.uint8)
    img_cols_hi = (cols // 256).astype(np.uint8)
    tile, bounds = tile_windows_np(img, 256)[0]
    assert bounds["coordinate_space"] == "nearest_expanded"
    box = tile_bounds_to_original(bounds, h, w)
    tile_rows = tile[..., 0].astype(int) * 256 + tile[..., 1]
    assert tile_rows.min() == box["top"]
    assert tile_rows.max() == box["top"] + box["height"] - 1
    # Columns: rebuild from an image that carries the high byte too.
    tile_c, _ = tile_windows_np(np.stack([img_cols_hi, img[..., 2], img[..., 2]], -1), 256)[0]
    tile_cols = tile_c[..., 0].astype(int) * 256 + tile_c[..., 1]
    assert tile_cols.min() == box["left"]
    assert tile_cols.max() == box["left"] + box["width"] - 1


def test_input_space_bounds_pass_through():
    box = tile_bounds_to_original(
        dict(top=44, left=54, height=256, width=256, coordinate_space='input'), 300, 310)
    assert box == dict(top=44, left=54, height=256, width=256, coordinate_space='original')
    with pytest.raises(ValueError):
        tile_bounds_to_original(dict(top=0, left=0, height=1, width=1, coordinate_space='x'), 1, 1)


@pytest.mark.parametrize("shape", [(64, 64), (64, 64, 1), (64, 64, 3), (64, 64, 4), (1, 1, 3),
                                   (100, 300, 3), (300, 310, 3)])
def test_ensemble_accepts_supported_shapes(monkeypatch, tmp_path, shape):
    _use_model(monkeypatch, BlobNet(), tmp_path, _clean_classical)
    res = EnsembleDetector().analyze(np.zeros(shape, np.uint8), 'shape_case')
    size = res["explanation"]["image_size"]
    assert (size["height"], size["width"]) == shape[:2]
    branch = res["branch_results"]["spatial_dl"]
    assert branch["tiles_scored"] == len(branch["tile_scores"]) >= 1
    assert branch["score"] == max(branch["tile_scores"])
    box = branch["winning_tile_original"]
    assert box["top"] + box["height"] <= shape[0] and box["left"] + box["width"] <= shape[1]


# --- Invalid inputs ----------------------------------------------------------------------

@pytest.mark.parametrize("bad,exc", [
    (np.zeros((5, 5, 2), np.uint8), ValueError),
    (np.zeros((0, 5), np.uint8), ValueError),
    (np.zeros((5,), np.uint8), ValueError),
    (np.full((4, 4), np.nan), ValueError),
    ([[0, 1], [2, 3]], TypeError),
    (12345, TypeError),
])
def test_invalid_inputs_raise_clear_errors(bad, exc):
    with pytest.raises(exc):
        EnsembleDetector._load_rgb(bad)


# --- Grad-CAM: tile selection, alignment, support -----------------------------------------

@pytest.mark.parametrize("blob,expected_tile", [((400, 300), (256, 256)), ((20, 30), (0, 0)),
                                                ((150, 450), (0, 256))])
def test_heatmap_peak_aligns_with_evidence_in_original_coordinates(monkeypatch, tmp_path, blob, expected_tile):
    _use_model(monkeypatch, BlobNet(), tmp_path, _clean_classical)
    img = np.zeros((512, 512, 3), np.uint8)
    y, x = blob
    img[y:y + 6, x:x + 6] = 255
    res = EnsembleDetector().analyze(img, 'align')
    branch, expl = res["branch_results"]["spatial_dl"], res["explanation"]

    # The explained tile is the one that produced the returned (max) score.
    assert (branch["winning_tile"]["top"], branch["winning_tile"]["left"]) == expected_tile
    assert expl["tile"] == branch["winning_tile"]
    assert expl["status"] == "generated" and expl["target_layer"] == "feat"
    assert expl["explained_score"] == pytest.approx(branch["score"], abs=1e-3)
    assert expl["score_consistent"] is True

    heat = _decode_png(expl["heatmap_b64"])
    assert heat.shape == (256, 256, 4)
    py, px = np.unravel_index(np.argmax(heat[..., 3]), heat.shape[:2])
    box = expl["tile_original"]
    assert box["top"] <= y and y + 6 <= box["top"] + box["height"]
    assert box["left"] <= x and x + 6 <= box["left"] + box["width"]
    assert abs(box["top"] + py - (y + 2.5)) <= 3 and abs(box["left"] + px - (x + 2.5)) <= 3


def test_heatmap_alignment_on_undersized_image(monkeypatch, tmp_path):
    _use_model(monkeypatch, BlobNet(), tmp_path, _clean_classical)
    img = np.zeros((100, 300, 3), np.uint8)
    img[48:52, 148:152] = 255
    expl = EnsembleDetector().analyze(img, 'small')["explanation"]
    assert expl["tile"]["coordinate_space"] == "nearest_expanded"
    box = expl["tile_original"]
    # Both expanded tiles (left 0 and 44) contain the whole blob; the first argmax wins.
    assert box == dict(top=0, left=0, height=100, width=256, coordinate_space='original')
    heat = _decode_png(expl["heatmap_b64"])[..., 3].astype(float)
    py, px = np.unravel_index(np.argmax(heat), heat.shape)
    # The heatmap is drawn stretched over the original box (as the dashboard does).
    oy = box["top"] + (py + 0.5) * box["height"] / heat.shape[0]
    ox = box["left"] + (px + 0.5) * box["width"] / heat.shape[1]
    assert abs(oy - 50) <= 2 and abs(ox - 150) <= 2


def test_gradcam_hooks_do_not_accumulate():
    model = SRNet(num_classes=2)
    for _ in range(3):
        generate_gradcam_overlay(model=model, target_layer=model.layer11,
                                 input_tensor=torch.rand(1, 3, 64, 64))
    assert not model.layer11._forward_hooks and not model.layer11._backward_hooks


def test_gradcam_details_and_margin_target():
    model = SRNet(num_classes=2)
    details = {}
    overlay, _ = generate_gradcam_overlay(model=model, target_layer=model.layer11,
                                          input_tensor=torch.rand(1, 3, 64, 64),
                                          target="logit_margin", alpha=0.3, details=details)
    assert overlay.shape == (64, 64, 3)
    assert details["heatmap"].shape == (64, 64)
    assert 0.0 <= details["heatmap"].min() and details["heatmap"].max() <= 1.0
    assert details["status"] in ("generated", "empty")
    assert details["logits"].shape == (1, 2)
    with pytest.raises(ValueError):
        generate_gradcam_overlay(model=model, target_layer=model.layer11,
                                 input_tensor=torch.rand(1, 3, 64, 64), alpha=1.5)


def test_layer_registry_and_unsupported_models():
    assert resolve_gradcam_layer(SRNet())[0] == "layer11"
    assert resolve_gradcam_layer(ZhuNet())[0] == "block2"
    with pytest.raises(GradCAMUnsupported):
        resolve_gradcam_layer(NoConvNet())
    model = PooledLayerNet()
    with pytest.raises(GradCAMUnsupported):
        GradCAM(model, model.head).generate_heatmap(torch.rand(1, 3, 32, 32))
    assert not model.head._forward_hooks


@pytest.mark.parametrize("model_cls", [NoConvNet, PooledLayerNet])
def test_unsupported_architecture_degrades_gracefully(monkeypatch, tmp_path, model_cls):
    _use_model(monkeypatch, model_cls(), tmp_path, _clean_classical)
    res = EnsembleDetector().analyze(np.zeros((256, 256, 3), np.uint8), 'unsupported')
    assert res["verdict"] in ("CLEAN", "UNCERTAIN", "STEGO_DETECTED")
    assert res["explanation"]["status"] == "unsupported"
    assert res["explanation"]["gradcam_b64"] == "" and res["explanation"]["heatmap_b64"] == ""
    assert any("Grad-CAM unavailable" in w for w in res["warnings"])


def test_heatmap_rgba_transparency_tracks_value():
    rgba = heatmap_to_rgba(np.array([[0.0, 0.5, 1.0, np.nan]], dtype=np.float32))
    assert rgba.shape == (1, 4, 4)
    assert list(rgba[0, :, 3]) == [0, 128, 255, 0]


def test_explanation_carries_caveat(monkeypatch, tmp_path):
    _use_model(monkeypatch, BlobNet(), tmp_path, _clean_classical)
    expl = EnsembleDetector().analyze(np.zeros((256, 256, 3), np.uint8), 'caveat')["explanation"]
    assert "not where hidden data is stored" in expl["caveat"]
