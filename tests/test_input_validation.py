"""
Input validation: corrupt files, unsupported extensions/formats/modes, grayscale and RGB
inputs, unusual dimensions and invalid image data -- at the API, in the shared validator,
and in the evaluation adapters the robustness pipeline uses.
"""

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.image_validation import (MAX_PIXELS, ImageValidationError, SUPPORTED_FORMATS,
                                  validate_image_bytes)
from app.main import app

client = TestClient(app)
RNG = np.random.default_rng(0)


def _encode(img, fmt, **kw):
    buf = io.BytesIO()
    img.save(buf, format=fmt, **kw)
    return buf.getvalue()


def _rgb(h=64, w=64):
    return Image.fromarray(RNG.integers(0, 256, (h, w, 3), dtype=np.uint8), "RGB")


def _post(data, name, ctype):
    return client.post("/analyze", files={"file": (name, io.BytesIO(data), ctype)})


# --- shared validator ---------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["L", "LA", "RGB", "RGBA", "P"])
def test_validator_accepts_8bit_png_modes(mode):
    img = validate_image_bytes(_encode(_rgb().convert(mode), "PNG"))
    assert img.mode == mode and img.format == "PNG"


@pytest.mark.parametrize("fmt,ext_mode", [("JPEG", "RGB"), ("JPEG", "L"), ("BMP", "RGB"),
                                          ("PPM", "L"), ("PPM", "RGB")])
def test_validator_accepts_supported_formats(fmt, ext_mode):
    img = validate_image_bytes(_encode(_rgb().convert(ext_mode), fmt))
    assert img.format in SUPPORTED_FORMATS


def test_validator_accepts_cmyk_jpeg():
    assert validate_image_bytes(_encode(_rgb().convert("CMYK"), "JPEG")).mode == "CMYK"


@pytest.mark.parametrize("fmt,kw", [("GIF", {}), ("TIFF", {}), ("WEBP", {"lossless": True}),
                                    ("ICO", {})])
def test_validator_rejects_unsupported_formats(fmt, kw):
    with pytest.raises(ImageValidationError) as e:
        validate_image_bytes(_encode(_rgb(), fmt, **kw))
    assert e.value.status_code == 415 and "Unsupported image format" in e.value.detail


@pytest.mark.parametrize("header", [b"II*\0", b"MM\0*", b"II+\0", b"MM\0+", b"II\0*", b"MM*\0"])
def test_tiff_is_rejected_before_pillow(header, monkeypatch):
    def unexpected_open(*args, **kwargs):
        pytest.fail("TIFF input reached the image parser")
    monkeypatch.setattr(Image, "open", unexpected_open)
    with pytest.raises(ImageValidationError) as err:
        validate_image_bytes(header + bytes(64))
    assert err.value.status_code == 415


def test_integer_tiff_disguised_as_png_is_rejected_before_analysis():
    # Keep mode-I input outside the scanner even if a filename and MIME type claim PNG.
    raw = _encode(Image.new("I", (64, 64), 7), "TIFF")
    response = _post(raw, "image.png", "image/png")
    assert response.status_code == 415
    assert "Unsupported image format" in response.json()["detail"]


@pytest.mark.parametrize("arr,mode", [
    (RNG.integers(0, 65535, (16, 16)).astype(np.uint16), "I;16"),
    (RNG.integers(0, 2, (16, 16)).astype(bool), "1"),
])
def test_validator_rejects_non_8bit_modes(arr, mode):
    img = Image.fromarray(arr)
    assert img.mode == mode
    with pytest.raises(ImageValidationError) as e:
        validate_image_bytes(_encode(img, "PNG"))
    assert e.value.status_code == 415 and "colour mode" in e.value.detail


@pytest.mark.parametrize("data", [
    b"",
    b"not an image at all",
    b"\x89PNG\r\n\x1a\n" + b"\x00" * 40,
    b"\xff\xd8\xff\xe0" + b"garbage" * 20,  # JPEG SOI then junk
    b"BM" + b"\x00" * 60,                    # BMP magic with nonsense header
])
def test_validator_rejects_invalid_data(data):
    with pytest.raises(ImageValidationError) as e:
        validate_image_bytes(data)
    assert e.value.status_code == 400


def test_validator_rejects_truncated_png_and_jpeg():
    png = _encode(_rgb(128, 128), "PNG")
    jpg = _encode(_rgb(128, 128), "JPEG", quality=90)
    for data in (png[: len(png) // 2], jpg[: len(jpg) // 2], png[:-12]):
        with pytest.raises(ImageValidationError) as e:
            validate_image_bytes(data)
        assert e.value.status_code == 400


def test_validator_rejects_oversized_dimensions_without_decoding():
    side = int(MAX_PIXELS ** 0.5) + 8
    # a large flat image compresses to a few KB, so this stays cheap
    data = _encode(Image.new("L", (side, side)), "PNG")
    with pytest.raises(ImageValidationError) as e:
        validate_image_bytes(data)
    assert e.value.status_code == 413


@pytest.mark.parametrize("size", [(1, 1), (1, 500), (500, 1), (7, 3), (257, 255), (300, 100)])
def test_validator_accepts_unusual_dimensions(size):
    w, h = size
    img = validate_image_bytes(_encode(_rgb(h, w), "PNG"))
    assert img.size == (w, h)


# --- API ------------------------------------------------------------------------------------

def test_api_rejects_unsupported_extension_and_type():
    r = _post(b"plain text", "notes.txt", "text/plain")
    assert r.status_code == 400


def test_api_rejects_gif_even_with_image_content_type():
    r = _post(_encode(_rgb(), "GIF"), "anim.gif", "image/gif")
    assert r.status_code == 415


def test_api_rejects_16bit_png_instead_of_clamping():
    img = Image.fromarray(RNG.integers(0, 65535, (32, 32)).astype(np.uint16))
    r = _post(_encode(img, "PNG"), "deep.png", "image/png")
    assert r.status_code == 415 and "16-bit" in r.json()["detail"]


def test_api_rejects_truncated_png():
    png = _encode(_rgb(128, 128), "PNG")
    r = _post(png[: len(png) // 2], "cut.png", "image/png")
    assert r.status_code == 400


def test_api_rejects_random_bytes_named_png():
    r = _post(RNG.integers(0, 256, 4096, dtype=np.uint8).tobytes(), "x.png", "image/png")
    assert r.status_code == 400


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "P"])
def test_api_accepts_grayscale_rgb_rgba_palette(mode):
    img = _rgb(64, 64).convert(mode)
    r = _post(_encode(img, "PNG"), f"{mode}.png", "image/png")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["verdict"] in ("STEGO_DETECTED", "UNCERTAIN", "CLEAN")
    assert body["branch_results"]["jpeg_dl"]["applicable"] is False


def test_api_routes_by_decoded_format_not_extension():
    jpeg_named_png = _encode(_rgb(), "JPEG", quality=90)
    r = _post(jpeg_named_png, "looks_like.png", "image/png")
    assert r.status_code == 200
    assert r.json()["branch_results"]["jpeg_dl"]["applicable"] is True
    png_named_jpg = _encode(_rgb(), "PNG")
    r = _post(png_named_jpg, "looks_like.jpg", "image/jpeg")
    assert r.status_code == 200
    assert r.json()["branch_results"]["jpeg_dl"]["applicable"] is False


@pytest.mark.parametrize("size", [(1, 500), (7, 3), (257, 255)])
def test_api_handles_unusual_dimensions(size):
    w, h = size
    r = _post(_encode(_rgb(h, w), "PNG"), "odd.png", "image/png")
    assert r.status_code == 200, r.text
    spatial = r.json()["branch_results"]["spatial_dl"]
    if spatial.get("image_size"):
        assert spatial["image_size"] == {"height": h, "width": w}


# --- evaluation adapters (what the robustness pipeline calls) -------------------------------

@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "P", "LA"])
def test_classical_adapters_handle_color_modes(tmp_path, mode):
    from app.evaluation.detectors import get_detector
    path = tmp_path / f"{mode}.png"
    _rgb(48, 48).convert(mode).save(path)
    for name in ("chi_square", "rs_analysis", "sample_pair"):
        res = get_detector(name).predict(str(path))
        assert 0.0 <= res["score"] <= 1.0 and res["prediction"] in (0, 1)


def test_grayscale_and_rgb_luma_paths_agree_for_gray_content(tmp_path):
    """An RGB image with R=G=B must score exactly like its L-mode twin (luma detectors)."""
    from app.evaluation.detectors import get_detector
    gray = RNG.integers(0, 256, (48, 48), dtype=np.uint8)
    Image.fromarray(gray, "L").save(tmp_path / "g.png")
    Image.fromarray(np.dstack([gray] * 3), "RGB").save(tmp_path / "rgb.png")
    for name in ("chi_square", "sample_pair", "rs_analysis"):
        d = get_detector(name)
        assert d.predict(str(tmp_path / "g.png"))["score"] == d.predict(str(tmp_path / "rgb.png"))["score"]


@pytest.mark.parametrize("payload", [b"", b"\x89PNG\r\n\x1a\n" + b"\x00" * 30, b"hello"])
def test_classical_adapters_raise_detector_error_on_corrupt_files(tmp_path, payload):
    from app.evaluation.detectors import DetectorImageError, get_detector
    path = tmp_path / "bad.png"
    path.write_bytes(payload)
    for name in ("chi_square", "rs_analysis", "sample_pair"):
        with pytest.raises(DetectorImageError):
            get_detector(name).predict(str(path))


@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (9, 1), (3, 3)])
def test_classical_functions_survive_tiny_arrays(shape):
    from app.classical import analyze_classical
    res = analyze_classical(RNG.integers(0, 256, shape, dtype=np.uint8))
    assert res["consensus_verdict"] in ("CLEAN", "UNCERTAIN", "STEGO_DETECTED")


def test_dct_histogram_adapter_refuses_png(tmp_path):
    from app.robustness.pipeline import DCTHistogramAdapter
    _rgb().save(tmp_path / "x.png")
    with pytest.raises(ValueError, match="only accepts JPEG"):
        DCTHistogramAdapter().predict(str(tmp_path / "x.png"))
    _rgb().save(tmp_path / "x.jpg", quality=90)
    assert DCTHistogramAdapter().predict(str(tmp_path / "x.jpg"))["prediction"] in (0, 1)
