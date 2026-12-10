import os
import torch
import numpy as np
import pytest

from app.jpeg_dl.model import JPEGNet
from app.jpeg_dl.dct_histogram import extract_dct_coefficients, analyze_dct_histogram
from app.jpeg_dl.predict import predict_jpeg_dl, load_jpeg_model, DEFAULT_MODEL_PATH

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def test_dct_coefficient_extraction():
    """Verify 8x8 block 2D DCT coefficient extraction shape."""
    img_np = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)
    dct_coeffs = extract_dct_coefficients(img_np, block_size=8)
    assert dct_coeffs.shape == (256, 256)
    assert dct_coeffs.dtype == np.float32


def test_dct_histogram_analysis():
    """Verify analyze_dct_histogram returns expected output schema."""
    img_np = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)
    res = analyze_dct_histogram(img_np)
    assert res["method"] == "dct_histogram"
    assert "p_value" in res
    assert "flagged" in res


def test_jpegnet_forward_pass_shape():
    """Verify JPEGNet PyTorch model forward pass tensor shapes."""
    model = JPEGNet(num_classes=2)
    dummy_input = torch.randn(2, 1, 256, 256)
    output = model(dummy_input)
    assert output.shape == (2, 2)


def test_jpegnet_defaults_to_single_channel():
    """
    JPEGNet's 1-channel default is deliberate, not an oversight: quantised DCT coefficients
    are defined per-plane, so luma is the correct input. The spatial branch defaults to 3.
    """
    assert JPEGNet(num_classes=2).in_channels == 1


def test_jpegnet_accepts_three_channels():
    """in_channels must be threaded through to the first conv, not just stored."""
    model = JPEGNet(num_classes=2, in_channels=3)
    output = model(torch.randn(2, 3, 256, 256))
    assert output.shape == (2, 2)


def test_predict_jpeg_dl_wrapper():
    """Verify predict_jpeg_dl returns complete dictionary schema."""
    dummy_img = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)
    res = predict_jpeg_dl(dummy_img)
    assert "applicable" in res
    assert res["model"] == "JPEGNet"
    assert 0.0 <= res["score"] <= 1.0
    assert isinstance(res["flagged"], bool)
    assert "dct_histogram" in res


def test_predict_reports_whether_weights_were_loaded():
    """
    The score must be accompanied by whether it came from trained weights.

    Regression guard: an earlier version silently instantiated a randomly-initialised
    JPEGNet when the checkpoint was missing, so the API served noise as a detection score
    with nothing in the response to indicate it.
    """
    dummy_img = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)
    res = predict_jpeg_dl(dummy_img)

    assert "weights_loaded" in res
    checkpoint_exists = os.path.isfile(os.path.join(PROJECT_ROOT, DEFAULT_MODEL_PATH))
    assert res["weights_loaded"] is checkpoint_exists


def test_load_jpeg_model_raises_when_weights_required():
    """Evaluation paths must fail loudly rather than score an untrained network."""
    if os.path.isfile(os.path.join(PROJECT_ROOT, DEFAULT_MODEL_PATH)):
        pytest.skip("a trained JPEG checkpoint exists, so the missing-weights path is moot")

    with pytest.raises(FileNotFoundError):
        load_jpeg_model(DEFAULT_MODEL_PATH, require_weights=True)


def test_jpegnet_flagged_agrees_with_score():
    """
    `jpegnet_flagged` must be the threshold applied to the reported score.

    An earlier version returned `score * 0.25` for sub-threshold predictions, so the score
    and the flag disagreed and the ensemble weighted a twice-thresholded value.
    """
    dummy_img = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)
    res = predict_jpeg_dl(dummy_img, threshold=0.5)
    assert res["jpegnet_flagged"] == (res["score"] > 0.5)


def test_non_jpeg_input_is_not_marked_applicable():
    """
    A bare numpy array carries no container format, so JPEG-ness is unknowable and the
    branch must not claim to apply. This is what makes the API's `applicable: false` on
    PNG input correct behaviour rather than a gap.
    """
    dummy_img = np.random.randint(0, 256, size=(256, 256), dtype=np.uint8)
    assert predict_jpeg_dl(dummy_img)["applicable"] is False
