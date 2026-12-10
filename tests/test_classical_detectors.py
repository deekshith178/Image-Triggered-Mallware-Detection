import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from app.classical.chi_square import analyze_chi_square
from app.classical.rs_analysis import analyze_rs
from app.classical.sample_pair import analyze_spa
from app.classical import analyze_classical
from data.embed_stego import embed_lsb_replacement, embed_spatial_adaptive_sim


@pytest.fixture
def clean_image():
    """Generate a clean synthetic grayscale image with natural spatial correlation (512x512)."""
    rng = np.random.default_rng(42)
    x = np.linspace(0, 4 * np.pi, 512)
    y = np.linspace(0, 4 * np.pi, 512)
    xx, yy = np.meshgrid(x, y)
    raw_noise = rng.normal(0, 12, size=(512, 512))
    smooth_noise = gaussian_filter(raw_noise, sigma=1.2)
    pattern = 127 + 55 * np.sin(xx) * np.cos(yy) + smooth_noise
    return np.clip(pattern, 0, 255).astype(np.uint8)


@pytest.fixture
def lsb_stego_image(clean_image):
    """Generate 0.4 bpp LSB replacement stego image."""
    return embed_lsb_replacement(clean_image, payload_bpp=0.4, seed=123)


@pytest.fixture
def wow_stego_image(clean_image):
    """Generate 0.4 bpp WOW spatial adaptive stego image."""
    return embed_spatial_adaptive_sim(clean_image, algorithm="wow", payload_bpp=0.4, seed=123)


def test_chi_square_clean(clean_image):
    """Verify Chi-square attack on clean image returns low stego probability."""
    res_clean = analyze_chi_square(clean_image)
    assert res_clean["method"] == "chi_square"
    assert res_clean["p_value"] < 0.5
    assert res_clean["flagged"] is False


def test_rs_analysis_payload_estimation(clean_image, lsb_stego_image):
    """Verify RS Analysis accurately estimates payload on LSB stego while reporting ~0 on clean cover."""
    res_clean = analyze_rs(clean_image)
    res_stego = analyze_rs(lsb_stego_image)

    assert res_clean["estimated_payload"] < 0.05
    assert res_clean["flagged"] is False
    assert abs(res_stego["estimated_payload"] - 0.40) < 0.15
    assert res_stego["flagged"] is True


def test_sample_pair_analysis_clean(clean_image):
    """Verify Sample Pair Analysis (SPA) on clean image."""
    res_clean = analyze_spa(clean_image)
    assert res_clean["method"] == "sample_pair"
    assert res_clean["P_count"] > 0
    assert res_clean["X_count"] > 0


def test_analyze_classical_unified(clean_image, lsb_stego_image):
    """Verify unified analyze_classical function output structure and verdicts."""
    res_clean = analyze_classical(clean_image)
    assert res_clean["consensus_verdict"] == "CLEAN"
    assert res_clean["any_flagged"] is False

    res_stego = analyze_classical(lsb_stego_image)
    assert res_stego["any_flagged"] is True


def test_classical_failure_on_adaptive_stego(clean_image, wow_stego_image):
    """
    Demonstrate that classical statistical detectors struggle against spatial adaptive stego (WOW).
    This empirical finding justifies the deep learning spatial branch in Phase 3.
    """
    res_wow = analyze_classical(wow_stego_image)
    assert res_wow["rs_analysis"]["estimated_payload"] < 0.35
