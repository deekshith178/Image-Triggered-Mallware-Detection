"""
DCTR feature extraction (app/jpeg_dl/dctr.py): definition checks on synthetic inputs, JPEG
decoding (luma without colour conversion, quality from the tables), and one NINJA pair.
"""

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.jpeg_dl import dctr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NINJA = PROJECT_ROOT / "jpeg dataset" / "NINJA" / "Raw"


def jpeg_bytes(arr, quality=80, mode=None, **kw):
    buf = io.BytesIO()
    img = Image.fromarray(arr) if mode is None else Image.fromarray(arr).convert(mode)
    img.save(buf, format="JPEG", quality=quality, **kw)
    return buf.getvalue()


def smooth(seed=0, h=96, w=128):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = 128 + 60 * np.sin(x / 9 + rng.uniform(0, 6)) * np.cos(y / 13) + rng.normal(0, 3, (h, w))
    return np.clip(np.stack([img, img * 0.9, img * 1.1], -1), 0, 255).astype(np.uint8)


def test_dimension_and_normalised_histograms():
    rng = np.random.default_rng(1)
    f = dctr.dctr_from_luma(rng.integers(0, 256, (64, 80)).astype(np.uint8), 80)
    assert f.shape == (dctr.FEATURE_DIM,) == (8000,)
    groups = f.reshape(64, 25, 5)
    assert np.allclose(groups.sum(axis=2), 1.0, atol=1e-5)
    assert (f >= 0).all() and (f <= 1).all()


def test_constant_image_puts_all_ac_mass_in_bin_zero():
    f = dctr.dctr_from_luma(np.full((40, 40), 100, np.uint8), 80).reshape(64, 25, 5)
    assert np.allclose(f[1:, :, 0], 1.0)          # every AC kernel responds 0
    assert np.allclose(f[0, :, dctr.T], 1.0)      # DC saturates at T


def test_basis_is_orthonormal():
    b = np.einsum("km,ln->klmn", dctr.C, dctr.C).reshape(64, 64)
    assert np.allclose(b @ b.T, np.eye(64), atol=1e-6)


@pytest.mark.parametrize("k, l", [(0, 1), (2, 3), (7, 7)])
def test_grid_aligned_basis_pattern_is_measured_at_phase_zero(k, l):
    q = dctr.quant_step(80)
    block = 2 * q * np.outer(dctr.C[k], dctr.C[l])           # coefficient 2q on B(k, l)
    y = 128 + np.tile(block, (6, 6))
    f = dctr.dctr_from_luma(y, 80, max_side=None).reshape(64, 25, 5)
    assert f[k * 8 + l, 0, 2] == 1.0                          # class (0, 0) -> bin round(2q / q)
    others = [i for i in range(1, 64) if i != k * 8 + l]
    assert np.allclose(f[others, 0, 0], 1.0)                  # orthogonal kernels see 0 there


@pytest.mark.parametrize("quality", [50, 70, 75, 80, 90, 95])
def test_estimate_quality_recovers_ijg_tables(quality):
    assert dctr.estimate_quality(dctr.ijg_table(quality)) == (quality, True)


def test_estimate_quality_flags_non_standard_tables():
    t = dctr.ijg_table(80).copy()
    t[5] += 7
    q, exact = dctr.estimate_quality(t)
    assert not exact and abs(q - 80) <= 2
    with pytest.raises(ValueError):
        dctr.estimate_quality([1, 2, 3])


@pytest.mark.parametrize("quality, step", [(70, 4.8), (80, 3.2), (90, 1.6), (40, 8.0), (100, 0.5)])
def test_quant_step(quality, step):
    assert dctr.quant_step(quality) == pytest.approx(step)


@pytest.mark.parametrize("h, w", [(3468, 4624), (1025, 700), (512, 512), (20, 3000)])
def test_aligned_crop(h, w):
    top, left, ch, cw = dctr.aligned_crop(h, w, max_side=1024)
    assert top % 8 == 0 and left % 8 == 0
    assert ch == min(h, 1024) and cw == min(w, 1024)
    assert top + ch <= h and left + cw <= w


def test_read_jpeg_luma_uses_decoded_luma_and_tables():
    arr = smooth()
    data = jpeg_bytes(arr, quality=80)
    luma, facts = dctr.read_jpeg_luma(data)
    assert facts["quality"] == 80 and facts["quality_exact"] and facts["mode"] == "RGB"
    assert luma.shape == arr.shape[:2] and luma.dtype == np.uint8
    rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), float)
    approx = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    assert np.abs(approx - luma).mean() < 2.0                 # same signal, not a round trip


def test_grayscale_jpeg_and_path_input(tmp_path):
    p = tmp_path / "g.jpg"
    p.write_bytes(jpeg_bytes(smooth()[..., 0], quality=90))
    f, facts = dctr.dctr_features(p)
    assert facts["mode"] == "L" and facts["quality"] == 90 and f.shape == (8000,)
    assert facts["crop"] == {"top": 0, "left": 0, "height": 96, "width": 128}


def test_rejects_non_jpeg_and_tiny_images():
    buf = io.BytesIO()
    Image.fromarray(smooth()).save(buf, format="PNG")
    with pytest.raises(ValueError, match="not a JPEG"):
        dctr.read_jpeg_luma(buf.getvalue())
    with pytest.raises(ValueError, match="too small"):
        dctr.dctr_features(jpeg_bytes(smooth(h=12, w=40)))


def test_features_change_with_a_dct_domain_perturbation():
    base = jpeg_bytes(smooth(3, 128, 128), quality=80)
    a = dctr.dctr_features(base)[0]
    luma, _ = dctr.read_jpeg_luma(base)
    q = dctr.quant_step(80)
    noisy = luma.astype(float) + np.tile(q * np.outer(dctr.C[3], dctr.C[4]), (16, 16))
    b = dctr.dctr_from_luma(noisy, 80)
    assert np.abs(a - b).sum() > 0.1
    assert np.array_equal(a, dctr.dctr_features(base)[0])     # deterministic


@pytest.mark.requires_dataset
def test_ninja_cover_and_stego_differ():
    cover = NINJA / "Cover" / "QF80" / "Camera" / "000001.jpg"
    stego = NINJA / "Stego" / "JUNIWARD" / "QF80" / "Camera" / "000001.jpg"
    if not cover.is_file() or not stego.is_file():
        pytest.skip("NINJA dataset not present locally")
    a, fa = dctr.dctr_features(cover)
    b, fb = dctr.dctr_features(stego)
    assert fa["quality"] == fb["quality"] == 80 and fa["crop"] == fb["crop"]
    assert np.abs(a - b).sum() > 0.5
