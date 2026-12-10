"""
POST /explain/tile: Grad-CAM for a user-chosen window (the dashboard's movable tile box).

The window must be cut exactly like a scoring tile, so at the scored tile's position it
reproduces the analysis' spatial score. Out-of-range positions are moved inside the image,
nothing is written to disk, and failures say why without leaking internals.
"""

import base64
import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app.ensemble import fusion
from app.explain.gradcam import GradCAMUnsupported

client = TestClient(main.app)
CHECKPOINT = os.path.join(main.PROJECT_ROOT, main.detector.spatial_model_path)
_skip_without_model = pytest.mark.skipif(
    not os.path.isfile(CHECKPOINT),
    reason="no spatial checkpoint (models/spatial_srnet.pt is not in Git; see docs/reproducibility.md)")


def needs_model(test):
    return pytest.mark.requires_checkpoint(_skip_without_model(test))


def png(size=(512, 600), seed=0):
    img = Image.fromarray(np.random.default_rng(seed).integers(0, 256, (*size, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def explain(data, left, top, name="x.png", ctype="image/png"):
    return client.post("/explain/tile", files={"file": (name, data, ctype)},
                       data={"left": str(left), "top": str(top)})


def decode_data_png(url):
    assert url.startswith("data:image/png;base64,")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


@needs_model
def test_scored_tile_reproduces_analysis_score():
    data = png(seed=1)
    analysis = client.post("/analyze", files={"file": ("x.png", data, "image/png")}).json()
    box = analysis["explanation"]["tile_original"]
    res = explain(data, box["left"], box["top"])
    assert res.status_code == 200
    body = res.json()
    assert body["tile"] == {"left": box["left"], "top": box["top"], "width": 256, "height": 256}
    assert body["score"] == pytest.approx(analysis["branch_results"]["spatial_dl"]["score"], abs=1e-3)
    assert body["moved_inside_image"] is False
    assert "uncalibrated" in body["score_kind"]
    assert res.headers["cache-control"] == "no-store"


@needs_model
def test_any_position_returns_heatmap_for_that_window():
    res = explain(png(seed=2), 37, 101)
    assert res.status_code == 200
    body = res.json()
    assert body["tile"] == {"left": 37, "top": 101, "width": 256, "height": 256}
    heat = decode_data_png(body["heatmap_b64"])
    assert heat.size == (256, 256) and heat.mode == "RGBA"
    assert decode_data_png(body["gradcam_b64"]).size == (256, 256)
    assert 0.0 <= body["score"] <= 1.0
    assert body["status"] in ("generated", "empty")
    assert "not where hidden data is stored" in body["caveat"]


@needs_model
def test_window_overhanging_the_edge_is_moved_inside():
    body = explain(png((300, 400), seed=3), 9999, 9999).json()
    assert body["tile"]["left"] == 400 - 256 and body["tile"]["top"] == 300 - 256
    assert body["requested"] == {"left": 9999, "top": 9999}
    assert body["moved_inside_image"] is True


@needs_model
def test_nothing_is_written_to_disk():
    os.makedirs(main.EXPLAIN_DIR, exist_ok=True)
    before = set(os.listdir(main.EXPLAIN_DIR))
    assert explain(png(seed=4), 10, 10).status_code == 200
    assert set(os.listdir(main.EXPLAIN_DIR)) == before


@needs_model
def test_image_smaller_than_a_window_is_refused():
    res = explain(png((200, 300)), 0, 0)
    assert res.status_code == 422
    assert "smaller than one" in res.json()["detail"]


def test_missing_model_is_503(monkeypatch):
    monkeypatch.setattr(fusion, "load_spatial_model", lambda *a, **k: (None, None, False))
    res = explain(png(), 0, 0)
    assert res.status_code == 503
    assert "No trained spatial checkpoint" in res.json()["detail"]


def test_unsupported_architecture_is_422(monkeypatch):
    class Model:
        img_size = 256

    def unsupported(model):
        raise GradCAMUnsupported("no convolutional layer")
    monkeypatch.setattr(fusion, "load_spatial_model", lambda *a, **k: (Model(), "cpu", True))
    monkeypatch.setattr(fusion, "resolve_gradcam_layer", unsupported)
    res = explain(png(), 0, 0)
    assert res.status_code == 422 and "not supported" in res.json()["detail"]


def test_internal_error_hides_details(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError(f"secret at {main.PROJECT_ROOT}\\models")
    monkeypatch.setattr(main.detector, "explain_window", boom)
    res = explain(png(), 0, 0)
    assert res.status_code == 500
    assert "secret" not in res.text and main.PROJECT_ROOT not in res.text


@pytest.mark.parametrize("left,top", [(-1, 0), (0, -5), ("a", 0), (0, 1.5), (10 ** 6, 0)])
def test_bad_coordinates_rejected(left, top):
    assert explain(png((64, 64)), left, top).status_code == 422


def test_missing_coordinates_rejected():
    res = client.post("/explain/tile", files={"file": ("x.png", png((64, 64)), "image/png")})
    assert res.status_code == 422


@pytest.mark.parametrize("data,name,ctype,status", [
    (b"", "e.png", "image/png", 400),
    (b"\x89PNG\r\n\x1a\n" + b"junk" * 10, "bad.png", "image/png", 400),
    (b"<svg/>", "x.png", "image/svg+xml", 415),
])
def test_invalid_uploads_rejected(data, name, ctype, status):
    assert explain(data, 0, 0, name=name, ctype=ctype).status_code == status


def test_oversized_upload_rejected(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)
    assert explain(png((128, 128)), 0, 0).status_code == 413
