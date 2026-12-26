"""Regression tests for release evidence, independent of real weights and services."""
import hashlib
import json

import httpx
import pytest

from tools import release_check as release
from tools import check_firebase_isolation as isolation


@pytest.mark.parametrize("invalid", [None, "FIREBASE_AUTH_EMULATOR_HOST", "FIRESTORE_EMULATOR_HOST",
                                    "GCLOUD_PROJECT", "GOOGLE_APPLICATION_CREDENTIALS"])
def test_isolation_runner_requires_local_demo(monkeypatch, invalid):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.setenv("FIREBASE_AUTH_EMULATOR_HOST", "127.0.0.1:9099")
    monkeypatch.setenv("FIRESTORE_EMULATOR_HOST", "127.0.0.1:8080")
    monkeypatch.setenv("GCLOUD_PROJECT", "demo-stegoshield")
    if invalid:
        monkeypatch.setenv(invalid, "unexpected")
        with pytest.raises(RuntimeError):
            isolation.check_environment()
    else:
        isolation.check_environment()


def test_missing_files_and_review_policy_fail_closed(tmp_path):
    models = tmp_path / "models"
    models.mkdir()
    sha = hashlib.sha256(b"candidate").hexdigest()
    policy = dict(jpeg_decides_stego=False, jpeg_clean_threshold=None,
                  jpeg_stego_threshold=None, jpeg_model_sha256=sha)
    (models / "decision_policy.json").write_text(json.dumps(policy))
    (models / "provenance.json").write_text(json.dumps({"spatial_checkpoint_sha256": sha}))
    checks, _ = release.check_models(tmp_path)
    assert checks == {"spatial_srnet.pt": False, "jpeg_dctr.npz": False, "jpeg_review_only": True}
    for name in ["spatial_srnet.pt", "jpeg_dctr.npz"]:
        (models / name).write_bytes(b"candidate")
    assert all(release.check_models(tmp_path)[0].values())
    policy["jpeg_clean_threshold"] = .1
    (models / "decision_policy.json").write_text(json.dumps(policy))
    (models / "spatial_srnet.pt").write_bytes(b"changed")
    checks, _ = release.check_models(tmp_path)
    assert not checks["jpeg_review_only"] and not checks["spatial_srnet.pt"]


def test_redirects_degraded_service_and_public_uploads_block_release():
    def handler(request):
        assert "authorization" not in request.headers
        if request.url.path == "/ready":
            return httpx.Response(200, json={"ready": True, "degraded": True})
        if request.method == "POST":
            return httpx.Response(200)
        return httpx.Response(302, headers={"location": "https://example.org/"})
    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
        assert not any(release.check_service(client).values())


@pytest.mark.parametrize("failure", ["none", "missing", "stale", "html", "wrong_version"])
def test_dashboard_release_checks_served_assets(failure):
    static = release.ROOT / "app" / "static"
    page = (static / "index.html").read_text(encoding="utf-8")
    if failure == "wrong_version":
        page = page.replace("?v=", "?v=0")

    def handler(request):
        name = request.url.path.rsplit("/", 1)[-1]
        mime = "text/css" if name.endswith(".css") else "text/javascript"
        data = (static / name).read_bytes()
        if name == "personal.js":
            if failure == "missing":
                return httpx.Response(404)
            if failure == "stale":
                data = b"// previous build"
            if failure == "html":
                mime = "text/html"
        return httpx.Response(200, content=data, headers={"content-type": mime})

    with httpx.Client(base_url="http://localhost", transport=httpx.MockTransport(handler)) as client:
        assert release.check_dashboard_assets(client, httpx.Response(200, text=page)) == (failure == "none")


def test_check_pins_includes_missing_packages(monkeypatch, tmp_path):
    def installed(package):
        if package == "torch":
            return "2.14.0+cpu"
        raise release.metadata.PackageNotFoundError(package)
    monkeypatch.setattr(release.metadata, "version", installed)
    lock = tmp_path / "pins.txt"
    lock.write_text("torch==2.14.0\nredis==6.4.0\n")
    assert release.differences(lock) == {"redis": {"expected": "6.4.0", "installed": None}}
    lock.write_text("redis>=6")
    with pytest.raises(ValueError):
        release.differences(lock)
