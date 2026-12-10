import numpy as np
import pytest
import torch

from app.spatial_dl.model import SRNet
from app.explain.gradcam import generate_gradcam_overlay
from app.ensemble.fusion import EnsembleDetector, analyze_image_full


def test_gradcam_overlay_generation():
    """Grad-CAM over the default 3-channel RGB spatial branch."""
    model = SRNet(num_classes=2)
    target_layer = model.layer11
    dummy_tensor = torch.randn(1, 3, 256, 256)
    dummy_img_np = np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8)

    overlay, b64_str = generate_gradcam_overlay(
        model=model,
        target_layer=target_layer,
        input_tensor=dummy_tensor,
        original_img_np=dummy_img_np
    )

    assert overlay.shape == (256, 256, 3)
    assert overlay.dtype == np.uint8
    assert len(b64_str) > 50


def test_gradcam_overlay_accepts_grayscale_target():
    """A 1-channel model and a 2-D overlay target must still produce an RGB overlay."""
    model = SRNet(num_classes=2, in_channels=1)
    overlay, b64_str = generate_gradcam_overlay(
        model=model,
        target_layer=model.layer11,
        input_tensor=torch.randn(1, 1, 128, 128),
        original_img_np=np.random.randint(0, 256, size=(128, 128), dtype=np.uint8),
    )
    assert overlay.shape == (128, 128, 3)
    assert len(b64_str) > 50


def test_gradcam_overlay_without_original_image():
    """
    With no overlay target the image is reconstructed from the tensor. squeeze() leaves a
    3-channel tensor channel-first, so this is the path that silently produced a
    (3, H, W)-shaped "image" before.
    """
    model = SRNet(num_classes=2)
    overlay, _ = generate_gradcam_overlay(
        model=model,
        target_layer=model.layer11,
        input_tensor=torch.rand(1, 3, 128, 128),
        original_img_np=None,
    )
    assert overlay.shape == (128, 128, 3)


def test_gradcam_overlay_resizes_heatmap_to_target():
    """
    The heatmap is produced at the tensor's resolution. When the overlay target is larger
    the blend used to broadcast-fail; the heatmap is interpolated to match instead (safe —
    it carries no LSB plane, unlike the input image).
    """
    model = SRNet(num_classes=2)
    overlay, _ = generate_gradcam_overlay(
        model=model,
        target_layer=model.layer11,
        input_tensor=torch.randn(1, 3, 128, 128),
        original_img_np=np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8),
    )
    assert overlay.shape == (256, 256, 3)


def test_ensemble_detector_schema():
    """Verify EnsembleDetector outputs complete schema matching deployment contract."""
    detector = EnsembleDetector()
    dummy_img = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)

    res = detector.analyze(dummy_img)

    assert res["verdict"] in ("STEGO_DETECTED", "UNCERTAIN", "CLEAN")
    assert 0.0 <= res["confidence"] <= 1.0
    assert "branch_results" in res
    assert "classical" in res["branch_results"]
    assert "spatial_dl" in res["branch_results"]
    assert "jpeg_dl" in res["branch_results"]
    assert "explanation" in res
    assert "gradcam_url" in res["explanation"]
    assert "latency_ms" in res
    assert "disclaimer" in res


def test_fusion_weights_are_a_distribution():
    """
    Excluding an untrained branch renormalises the remainder, so the weights must always
    sum to 1. If they did not, `confidence` would stop being a weighted mean and a degraded
    run's number would not be comparable with a healthy run's.
    """
    res = EnsembleDetector().analyze(
        np.random.randint(0, 256, size=(128, 128), dtype=np.uint8))
    weights = res["fusion_weights"]

    assert abs(sum(weights.values()) - 1.0) < 1e-3, weights
    # Excluded branches are absent, never present with weight 0.
    assert all(w > 0 for w in weights.values()), weights
    assert 'classical' in weights, "the classical branch never needs a checkpoint"


def test_degraded_flag_tracks_spatial_weights():
    """
    `degraded` must mean what it says: the deep branch is in the fusion iff its weights
    loaded. An untrained SRNet scoring at 0.70 weight was the original failure — random
    output presented as a confident verdict.
    """
    res = EnsembleDetector().analyze(
        np.random.randint(0, 256, size=(128, 128), dtype=np.uint8))

    spatial_trained = res["branch_results"]["spatial_dl"]["weights_loaded"]
    assert res["degraded"] is not spatial_trained
    assert ('spatial_dl' in res["fusion_weights"]) is spatial_trained

    if not spatial_trained:
        # A degraded run has to say so in the response, not only in a boolean.
        assert any("spatial checkpoint" in w for w in res.get("warnings", []))
        # Classical alone carries the whole verdict.
        assert res["fusion_weights"] == {"classical": 1.0}


def test_jpeg_branch_not_applicable_for_png_input():
    """Spatial-domain input: the JPEG branch must decline rather than hold fusion weight."""
    res = EnsembleDetector().analyze(
        np.random.randint(0, 256, size=(128, 128), dtype=np.uint8))

    assert res["branch_results"]["jpeg_dl"]["applicable"] is False
    assert "jpeg_dl" not in res["fusion_weights"]


def test_verdict_agrees_with_confidence_thresholds():
    """The band verdict is a band on `confidence`; the two must never disagree."""
    res = EnsembleDetector().analyze(
        np.random.randint(0, 256, size=(256, 256), dtype=np.uint8))
    c = res["confidence"]

    expected = "STEGO_DETECTED" if c >= 0.55 else ("UNCERTAIN" if c >= 0.35 else "CLEAN")
    assert res["fusion"]["verdict"] == res["decision"]["band_verdict"] == expected
    if not res["decision"]["abstained"] and res["decision"]["rule"] == "score_band":
        assert res["verdict"] == expected


def test_rgb_input_is_not_collapsed_to_luma():
    """
    The deep branch must see RGB. A colour image whose channels differ has to survive to
    the detector — collapsing to luma is exactly what the SRNet rationale rules out.
    """
    rng = np.random.default_rng(7)
    img = np.stack([
        rng.integers(0, 256, size=(128, 128), dtype=np.uint8),
        rng.integers(0, 256, size=(128, 128), dtype=np.uint8),
        rng.integers(0, 256, size=(128, 128), dtype=np.uint8),
    ], axis=-1)

    rgb_np, is_jpeg = EnsembleDetector._load_rgb(img)
    assert rgb_np.shape == (128, 128, 3)
    assert is_jpeg is False
    assert np.array_equal(rgb_np, img), "channels must be preserved bit-for-bit"


def test_analyze_image_full_convenience():
    """Verify convenience function analyze_image_full."""
    dummy_img = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)
    res = analyze_image_full(dummy_img)
    assert "verdict" in res
    assert "confidence" in res
