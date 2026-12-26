"""
Deployment hardening: CORS, security headers, streamed upload limits, malformed requests,
concurrency, liveness vs readiness, restricted checkpoint loading and environment config.
See docs/deployment_docker.md and docs/reproducibility.md.
"""

import io
import json
import os
import subprocess
import sys
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app import config
from app.checkpoints import ALLOW_UNSAFE_ENV, CheckpointLoadError, load_checkpoint

client = TestClient(main.app)
CHECKPOINT = os.path.join(main.PROJECT_ROOT, "models", "spatial_srnet.pt")
needs_checkpoint = pytest.mark.skipif(
    not os.path.isfile(CHECKPOINT),
    reason="no spatial checkpoint (models/spatial_srnet.pt is not in Git; see docs/reproducibility.md)")


def png_bytes(size=(256, 256), seed=0):
    arr = np.random.default_rng(seed).integers(0, 256, (*size, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def upload(path="/analyze", data=None, name="image.png", ctype="image/png", c=client):
    return c.post(path, files={"file": (name, data if data is not None else png_bytes(), ctype)})


# --- Configuration parsing ------------------------------------------------------------------

@pytest.mark.parametrize("raw, expected", [
    (None, []),
    ("", []),
    ("  ", []),
    ("http://a.example", ["http://a.example"]),
    ("http://a.example/, http://b.example ,http://a.example", ["http://a.example", "http://b.example"]),
    ("*", ["*"]),
])
def test_parse_cors_origins(raw, expected):
    assert config.parse_cors_origins(raw) == expected


def test_env_int_clamps_and_falls_back(monkeypatch):
    monkeypatch.setenv("X_TEST_INT", "500")
    assert config.env_int("X_TEST_INT", 20, 1, 200) == 200
    monkeypatch.setenv("X_TEST_INT", "0")
    assert config.env_int("X_TEST_INT", 20, 1, 200) == 1
    monkeypatch.setenv("X_TEST_INT", "twenty")
    assert config.env_int("X_TEST_INT", 20, 1, 200) == 20


def test_env_bool(monkeypatch):
    for raw, expected in [("1", True), ("TRUE", True), ("off", False), ("0", False), ("maybe", True)]:
        monkeypatch.setenv("X_TEST_BOOL", raw)
        assert config.env_bool("X_TEST_BOOL", True) is expected


# --- CORS and headers -----------------------------------------------------------------------

def test_cors_is_off_by_default():
    """The dashboard is same-origin; a foreign page must not get CORS access."""
    assert config.CORS_ORIGINS == [], "test run expects STEGOSHIELD_CORS_ORIGINS unset"
    res = client.get("/health", headers={"Origin": "https://evil.example"})
    assert res.status_code == 200
    assert "access-control-allow-origin" not in res.headers
    assert "access-control-allow-credentials" not in res.headers
    pre = client.options("/analyze", headers={"Origin": "https://evil.example",
                                               "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in pre.headers


@pytest.mark.parametrize("path", ["/", "/health", "/static/dashboard.css"])
def test_security_headers_on_responses(path):
    res = client.get(path)
    assert res.status_code == 200
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["referrer-policy"] == "no-referrer"
    assert res.headers["x-frame-options"] == "DENY"


# --- Upload size limits ---------------------------------------------------------------------

def test_chunked_upload_without_content_length_is_capped():
    """A chunked body has no Content-Length, so only the streaming cap can stop it."""
    boundary = "stegoshieldboundary"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
            f"filename=\"big.png\"\r\nContent-Type: image/png\r\n\r\n").encode()
    chunk = b"\0" * (1024 * 1024)
    sent = {"bytes": 0}

    def body():
        yield head
        for _ in range(main.MAX_UPLOAD_BYTES // len(chunk) + 4):
            sent["bytes"] += len(chunk)
            yield chunk
        yield f"\r\n--{boundary}--\r\n".encode()

    res = client.post("/analyze", content=body(),
                      headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert res.status_code == 413
    assert "upload limit" in res.json()["detail"]


def test_share_target_is_size_limited():
    res = client.post("/share-target", content=b"x",
                      headers={"Content-Type": "multipart/form-data; boundary=x",
                               "Content-Length": str(main.MAX_UPLOAD_BYTES * 2)})
    assert res.status_code == 413


# --- Malformed requests ---------------------------------------------------------------------

@pytest.mark.parametrize("kwargs, statuses", [
    ({"content": b"not multipart at all", "headers": {"Content-Type": "multipart/form-data; boundary=zz"}}, {400, 422}),
    ({"content": b"--zz\r\ngarbage", "headers": {"Content-Type": "multipart/form-data"}}, {400, 422}),
    ({"json": {"file": "aGVsbG8="}}, {422}),
    ({"data": {"file": "just a string"}}, {422}),
    ({}, {422}),
])
def test_malformed_requests_are_client_errors(kwargs, statuses):
    res = client.post("/analyze", **kwargs)
    assert res.status_code in statuses, res.text
    assert "Traceback" not in res.text and "site-packages" not in res.text


@pytest.mark.parametrize("data, status", [
    (b"\x89PNG\r\n\x1a\n" + b"\0" * 64, {400}),         # PNG signature, garbage body
    (b"GIF89a" + b"\0" * 64, {400, 415}),                 # not a supported, decodable image
    (b"<svg xmlns='http://www.w3.org/2000/svg'/>", {400}),  # text posing as PNG
])
def test_invalid_file_content_rejected(data, status):
    res = upload(data=data)
    assert res.status_code in status
    assert "Traceback" not in res.text


def test_traversal_filename_never_reaches_the_filesystem():
    res = upload(name="../../../etc/passwd.png")
    assert res.status_code == 200
    body = res.json()
    assert body["input"]["file_name"] == "passwd.png"
    assert body["input"]["file_name_was_sanitized"] is True
    assert "/etc" not in json.dumps(body["input"])


# --- Concurrency ----------------------------------------------------------------------------

def test_concurrent_analyses_all_succeed_with_unique_ids():
    n = 6
    with TestClient(main.app) as shared:
        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(lambda i: upload(data=png_bytes(seed=i), c=shared), range(n)))
        assert [r.status_code for r in results] == [200] * n
        ids = [r.json()["analysis_id"] for r in results]
        assert len(set(ids)) == n
        hashes = {r.json()["input"]["sha256"] for r in results}
        assert len(hashes) == n  # each response describes its own upload
        for analysis_id in ids:
            assert shared.get(f"/reports/{analysis_id}.json").status_code == 200


def test_liveness_answers_while_an_analysis_is_running(monkeypatch):
    """Scoring runs in a worker thread, so /health is not blocked behind it."""
    started, release = threading.Event(), threading.Event()
    real_analyze = main.detector.analyze

    def slow_analyze(img, request_id=None, **kwargs):
        started.set()
        release.wait(timeout=30)
        return real_analyze(img, request_id=request_id, **kwargs)

    monkeypatch.setattr(main.detector, "analyze", slow_analyze)
    with TestClient(main.app) as shared:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(upload, c=shared)
            assert started.wait(timeout=30)
            t0 = time.perf_counter()
            health = shared.get("/health")
            elapsed = time.perf_counter() - t0
            release.set()
            assert pending.result(timeout=60).status_code == 200
    assert health.status_code == 200
    assert elapsed < 5, f"/health waited {elapsed:.1f}s behind the analysis"


# --- Liveness vs readiness and model-loading failures --------------------------------------

def test_health_reports_limits_and_points_to_readiness():
    body = client.get("/health").json()
    assert body["limits"]["max_upload_bytes"] == main.MAX_UPLOAD_BYTES
    assert body["readiness_url"] == "/ready"


@pytest.mark.requires_checkpoint
@needs_checkpoint
def test_ready_when_spatial_checkpoint_loads():
    res = client.get("/ready")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["ready"] is True and body["degraded"] is False
    assert body["models"]["spatial_dl"] == {"state": "loaded", "required": True}
    assert body["models"]["jpeg_dl"]["required"] is False
    assert res.headers["cache-control"] == "no-store"


def test_not_ready_when_checkpoint_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(main.detector, "spatial_model_path", str(tmp_path / "absent.pt"))
    res = client.get("/ready")
    assert res.status_code == 503
    assert res.json()["models"]["spatial_dl"]["state"] == "missing"
    # Liveness is unaffected.
    assert client.get("/health").status_code == 200


def test_missing_checkpoint_can_be_declared_acceptable(monkeypatch, tmp_path):
    monkeypatch.setattr(main.detector, "spatial_model_path", str(tmp_path / "absent.pt"))
    monkeypatch.setattr(config, "REQUIRE_SPATIAL_MODEL", False)
    res = client.get("/ready")
    assert res.status_code == 200
    body = res.json()
    assert body["ready"] is True and body["degraded"] is True


def test_corrupt_checkpoint_fails_readiness_but_not_the_api(monkeypatch, tmp_path):
    bad = tmp_path / "corrupt_spatial.pt"
    bad.write_bytes(b"this is not a torch checkpoint" * 100)
    monkeypatch.setattr(main.detector, "spatial_model_path", str(bad))

    res = client.get("/ready")
    assert res.status_code == 503
    state = res.json()["models"]["spatial_dl"]
    assert state["state"] == "failed"
    assert str(tmp_path) not in res.text and "corrupt_spatial" not in res.text
    # Second probe uses the remembered failure rather than re-reading the file.
    assert client.get("/ready").json()["models"]["spatial_dl"]["state"] == "failed"

    assert client.get("/health").status_code == 200
    analysed = upload()
    assert analysed.status_code == 200
    body = analysed.json()
    assert body["degraded"] is True
    assert body["branch_results"]["spatial_dl"]["weights_loaded"] is False
    assert str(tmp_path) not in analysed.text


# --- Restricted checkpoint loading ----------------------------------------------------------

class _Payload:
    """Pickles to a call of os.mkdir: proof of code execution if it ever runs."""

    def __init__(self, target):
        self.target = target

    def __reduce__(self):
        return (os.mkdir, (self.target,))


def test_checkpoint_with_code_is_refused_without_running_it(tmp_path):
    marker = tmp_path / "code_ran"
    path = tmp_path / "evil.pt"
    torch.save({"model_state_dict": {}, "extra": _Payload(str(marker))}, path)
    with pytest.raises(CheckpointLoadError):
        load_checkpoint(str(path))
    assert not marker.exists()


def test_unsafe_fallback_requires_explicit_opt_in(tmp_path, monkeypatch):
    from fractions import Fraction  # a harmless global outside the allowlist
    path = tmp_path / "needs_unpickle.pt"
    torch.save({"model_state_dict": {}, "ratio": Fraction(1, 3)}, path)
    monkeypatch.delenv(ALLOW_UNSAFE_ENV, raising=False)
    with pytest.raises(CheckpointLoadError, match=ALLOW_UNSAFE_ENV):
        load_checkpoint(str(path))
    monkeypatch.setenv(ALLOW_UNSAFE_ENV, "1")
    assert load_checkpoint(str(path))["ratio"] == Fraction(1, 3)


def test_plain_tensor_checkpoint_loads(tmp_path):
    path = tmp_path / "plain.pt"
    torch.save({"model_state_dict": {"w": torch.ones(2)}, "epoch": 3, "config": {"lr": 1e-4}}, path)
    ck = load_checkpoint(str(path))
    assert ck["epoch"] == 3 and torch.equal(ck["model_state_dict"]["w"], torch.ones(2))


@pytest.mark.requires_checkpoint
@needs_checkpoint
def test_trained_checkpoint_loads_with_restricted_unpickling():
    ck = load_checkpoint(CHECKPOINT)
    assert {"model_state_dict", "arch", "img_size", "crop_mode"} <= set(ck)


# --- Environment-driven configuration (fresh interpreter) ----------------------------------

def test_environment_configuration_takes_effect(tmp_path):
    """An inference-only startup reads CORS, upload limit and model path from the environment."""
    script = textwrap.dedent("""
        import json
        import sys

        # Model the Docker image's missing training dataset package.
        sys.modules["data"] = None
        from fastapi.testclient import TestClient
        import app.main as main
        import secrets
        from app.access import Access, digest
        secret = secrets.token_urlsafe(32)
        main.app.state.access = Access({"fixture": digest(secret)})
        c = TestClient(main.app, base_url="https://testserver", headers={"Authorization": "Bearer fixture:" + secret})
        allowed = c.get("/health", headers={"Origin": "http://allowed.example"})
        other = c.get("/health", headers={"Origin": "http://other.example"})
        pre = c.options("/analyze", headers={"Origin": "http://allowed.example",
                                             "Access-Control-Request-Method": "POST"})
        big = c.post("/analyze", files={"file": ("a.png", b"x" * (1024 * 1024 + 10), "image/png")})
        ready = c.get("/ready")
        print(json.dumps({
            "training_loaded": any(name in sys.modules for name in (
                "app.spatial_dl.train", "app.jpeg_dl.train")),
            "allowed": allowed.headers.get("access-control-allow-origin"),
            "credentials": allowed.headers.get("access-control-allow-credentials"),
            "other": other.headers.get("access-control-allow-origin"),
            "preflight": [pre.status_code, pre.headers.get("access-control-allow-origin")],
            "limit": c.get("/health").json()["limits"]["max_upload_bytes"],
            "big": [big.status_code, big.json()["detail"]],
            "ready": [ready.status_code, ready.json()["models"]["spatial_dl"]["state"]],
        }))
    """)
    env = {**os.environ,
           "STEGOSHIELD_CORS_ORIGINS": "http://allowed.example",
           "STEGOSHIELD_MAX_UPLOAD_MB": "1",
           "STEGOSHIELD_SPATIAL_MODEL": "models/does_not_exist.pt",
           "STEGOSHIELD_LOG_DIR": str(tmp_path / "logs")}
    proc = subprocess.run([sys.executable, "-c", script], cwd=main.PROJECT_ROOT, env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["training_loaded"] is False
    assert out["allowed"] == "http://allowed.example"
    assert out["credentials"] is None
    assert out["other"] is None
    assert out["preflight"] == [200, "http://allowed.example"]
    assert out["limit"] == 1024 * 1024
    assert out["big"][0] == 413 and "1 MB" in out["big"][1]
    assert out["ready"] == [503, "missing"]
    assert (tmp_path / "logs" / "requests.log").is_file()
