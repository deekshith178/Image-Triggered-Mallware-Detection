import os
import io
import re
import pytest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app, EXPLAIN_DIR

client = TestClient(app)


def test_health_endpoint():
    """
    /health reports liveness *and* whether trained checkpoints are present.

    The previous version asserted `== {"status": "ok", "version": "1.0.0"}` exactly, which
    is why the endpoint could not grow the `degraded` flag: a service running with no
    checkpoint looked identical to a healthy one, and the only way to find out was to post
    an image and read the per-branch flags.
    """
    response = client.get("/health")
    assert response.status_code == 200

    body = response.json()
    assert body["status"] == "ok"
    assert body["version"] == "1.0.0"
    assert isinstance(body["degraded"], bool)
    assert set(body["models"]) == {"spatial_dl", "jpeg_dl", "jpeg_dctr", "jpeg_cnn"}
    assert body["models"]["spatial_dl"] in ("loaded", "missing")

    # The flag must agree with the filesystem, not be a constant.
    assert body["degraded"] is (body["models"]["spatial_dl"] == "missing")


def test_analyze_image_endpoint():
    """Verify POST /analyze returns structured steganalysis JSON response."""
    # Create in-memory synthetic PNG image
    img_array = np.random.randint(0, 256, size=(512, 512), dtype=np.uint8)
    img = Image.fromarray(img_array)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)

    files = {"file": ("test_image.png", buf, "image/png")}
    response = client.post("/analyze", files=files)

    assert response.status_code == 200
    json_data = response.json()

    assert json_data["verdict"] in ("STEGO_DETECTED", "UNCERTAIN", "CLEAN")
    assert 0.0 <= json_data["confidence"] <= 1.0
    assert "branch_results" in json_data
    assert "classical" in json_data["branch_results"]
    assert "spatial_dl" in json_data["branch_results"]
    spatial = json_data["branch_results"]["spatial_dl"]
    assert spatial["tiles_scored"] == 4
    assert spatial["crop_mode"] == "tiled_256"
    assert spatial["winning_tile"]["coordinate_space"] == "input"
    assert "jpeg_dl" in json_data["branch_results"]
    assert "explanation" in json_data
    assert "latency_ms" in json_data
    assert "disclaimer" in json_data


def test_analyse_alias_matches_analyze_contract():
    """
    deployment.md §5 documents `/analyse`; the original route is `/analyze`. Both must be
    live, or the documented curl commands 404 against a server that is working fine.
    """
    img = Image.fromarray(np.random.randint(0, 256, size=(128, 128), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)

    response = client.post("/analyse", files={"file": ("x.png", buf, "image/png")})
    assert response.status_code == 200
    assert response.json()["verdict"] in ("STEGO_DETECTED", "UNCERTAIN", "CLEAN")


def test_fusion_weights_sum_to_one():
    """
    Fusion renormalises when a branch is excluded, so the weights must always form a
    distribution. Otherwise `confidence` stops being a weighted mean on [0, 1] and the
    number the API reports is not comparable between a degraded and a healthy run.
    """
    img = Image.fromarray(np.random.randint(0, 256, size=(128, 128), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)

    body = client.post("/analyze", files={"file": ("x.png", buf, "image/png")}).json()
    weights = body["fusion_weights"]

    assert abs(sum(weights.values()) - 1.0) < 1e-3, weights
    assert all(w > 0 for w in weights.values()), "an excluded branch must be absent, not zero-weighted"
    # PNG input: the JPEG branch does not apply and must not hold weight.
    assert "jpeg_dl" not in weights


@pytest.mark.parametrize("size", [(1, 1), (100, 300)])
def test_analyze_exposes_branch_contributions(size):
    """
    Every branch's part in `confidence` is visible: included branches carry weight x score,
    excluded ones a reason, and the contributions add up to the reported confidence.
    Also covers images smaller than one tile, which are scored on a nearest-expanded grid.
    """
    img = Image.fromarray(np.random.randint(0, 256, size=(*size, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)

    body = client.post("/analyze", files={"file": ("x.png", buf, "image/png")}).json()
    fusion = body["fusion"]
    included = [c for c in fusion["components"] if c["included"]]
    assert {c["branch"] for c in included} == set(body["fusion_weights"])
    assert sum(c["contribution"] for c in included) == pytest.approx(body["confidence"], abs=1e-3)
    assert all(c.get("reason") for c in fusion["components"] if not c["included"])
    assert {k: fusion["thresholds"][k] for k in ("stego_detected", "uncertain")} ==         {"stego_detected": 0.55, "uncertain": 0.35}
    assert fusion["thresholds"]["source"].startswith("legacy hand-set")
    # Smaller than one 256 px window: the tiles are nearest-enlarged, which is outside the
    # validated scope, so the policy abstains and says why.
    assert body["verdict"] == "UNCERTAIN"
    assert "unsupported_input" in body["decision"]["uncertainty_reasons"]

    expl = body["explanation"]
    assert expl["image_size"] == {"height": size[0], "width": size[1]}
    if expl["gradcam_b64"]:
        box = expl["tile_original"]
        assert box["top"] + box["height"] <= size[0] and box["left"] + box["width"] <= size[1]
        assert "not where hidden data is stored" in expl["caveat"]


def test_get_explain_image_endpoint():
    """Verify GET /explain/{request_id}.png serves the Grad-CAM PNG."""
    # Write via EXPLAIN_DIR, not a CWD-relative path: the endpoint resolves against the
    # project root, so a test using "app/explain/output" only passed when pytest happened
    # to be invoked from the repository root.
    os.makedirs(EXPLAIN_DIR, exist_ok=True)
    from app.main import report_store
    report_store.put("test_req_999", {}, owner="fixture")
    test_file = os.path.join(EXPLAIN_DIR, "test_req_999.png")
    Image.new("RGB", (64, 64), color="red").save(test_file)

    try:
        response = client.get("/explain/test_req_999.png")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/png"
    finally:
        os.remove(test_file)


def test_explain_rejects_ids_outside_the_allowlist():
    """
    request_id lands in a filesystem join, so anything outside [A-Za-z0-9_-] is refused
    before the join happens. A dot needs no URL encoding to reach the handler, which makes
    this the deterministic half of the traversal guard.
    """
    response = client.get("/explain/req.999.png")
    assert response.status_code == 400
    assert "Malformed" in response.json()["detail"]


def test_explain_rejects_encoded_path_traversal():
    """
    A percent-encoded separator survives routing and is decoded before use, so
    `..%2F..%2F` would otherwise escape EXPLAIN_DIR.
    """
    response = client.get("/explain/..%2F..%2Fmain.png")

    # 400 is the guard firing on the decoded value. Some client/ASGI versions normalise the
    # path before it reaches the route, yielding 404. Either way nothing outside
    # EXPLAIN_DIR is served, which is the property under test.
    assert response.status_code in (400, 404)
    assert response.headers.get("content-type") != "image/png"


def test_invalid_file_upload():
    """Verify POST /analyze rejects non-image or empty files with 400 HTTP status."""
    files = {"file": ("test.txt", io.BytesIO(b"not an image"), "text/plain")}
    response = client.post("/analyze", files=files)
    assert response.status_code == 400


@pytest.mark.parametrize('filename', ['', 'missing_type.png'])
def test_upload_without_content_type_is_a_client_error(filename):
    """
    `content_type` and `filename` are both optional in a multipart body. Dereferencing
    either turned a malformed request into a 500 — the server blaming itself for the
    client's mistake. Invalid multipart fields may be rejected by FastAPI with 422
    before the endpoint runs; malformed image bytes reach its 400 guard.
    """
    response = client.post("/analyze", files={"file": (filename, io.BytesIO(b"junk"), "")})
    assert response.status_code in (400, 422) if not filename else response.status_code == 400


def test_empty_image_upload_rejected():
    """A zero-byte body with a valid image extension must not reach the detector."""
    response = client.post("/analyze", files={"file": ("empty.png", io.BytesIO(b""), "image/png")})
    assert response.status_code == 400


def test_corrupted_image_rejected():
    """Bytes that claim to be a PNG but are not must fail verification, not the detector."""
    files = {"file": ("bad.png", io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"garbage" * 8), "image/png")}
    response = client.post("/analyze", files=files)
    assert response.status_code == 400
    assert "Corrupted" in response.json()["detail"]

def test_pwa_manifest_endpoints():
    """Verify Web App Manifest endpoints serve valid JSON with PWA and Share Target schema."""
    for path in ("/manifest.webmanifest", "/manifest.json"):
        response = client.get(path)
        assert response.status_code == 200
        assert "application/manifest+json" in response.headers["content-type"]
        manifest = response.json()
        assert manifest["name"] == "AI-Powered Image-Triggered Malware Detection"
        assert manifest["display"] == "standalone"
        assert "icons" in manifest and len(manifest["icons"]) >= 2
        assert "share_target" in manifest
        assert manifest["share_target"]["action"] == "/share-target"


def test_pwa_service_worker_endpoint():
    """Verify Service Worker is served with root scope permissions."""
    response = client.get("/sw.js")
    assert response.status_code == 200
    assert "application/javascript" in response.headers["content-type"]
    assert response.headers.get("service-worker-allowed") == "/"
    shell = re.search(r"const CACHE_NAME = 'stegoshield-shell-v(\d+)';", response.text)
    assert shell
    asset = f"/static/analysis-view.js?v={shell.group(1)}"
    assert f"'{asset}'" in response.text
    page = client.get("/")
    assert page.status_code == 200
    assert f'src="{asset}"' in page.text
    assert "/report" in response.text
    assert "/share-target" in response.text
    assert "url.pathname.startsWith('/static/')" in response.text
    assert "'/'," not in response.text


def test_pwa_share_target_fallback():
    """Verify /share-target accepts file post and returns redirect HTML shell."""
    buf = io.BytesIO(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    files = {"file": ("shared.png", buf, "image/png")}
    response = client.post("/share-target", files=files)
    assert response.status_code == 200
    assert "shared=true" in response.text

