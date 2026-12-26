"""Exercise the real authorization boundary, without the functional test credentials."""
import io
import json
import secrets
import sys

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.access import Access, digest, read_keys
from tools import manage_access


@pytest.fixture
def site(monkeypatch):
    credentials = {name: secrets.token_urlsafe(32) for name in ("alice", "bob")}
    guard = Access({k: digest(v) for k, v in credentials.items()})
    monkeypatch.setattr(main.app.state, "access", guard)
    with TestClient(main.app, base_url="https://testserver") as client:
        yield client, guard, credentials


def bearer(keys, name="alice"):
    return {"Authorization": "Bearer " + name + ":" + keys[name]}


def test_browser_sign_in(site):
    c, _, keys = site
    html = {"Accept": "text/html"}
    page = c.get("/", headers=html)
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert 'id="loginForm"' in page.text and keys["alice"] not in page.text
    assert "no-store" in page.headers["cache-control"]
    assert c.post("/analyze", headers=html).status_code == 401
    assert c.get("/reports/foo.json", headers=html).status_code == 401
    failed = c.get("/auth/me", headers={"Authorization": "Bearer alice:wrong"})
    assert failed.status_code == 401 and "www-authenticate" not in failed.headers
    assert c.get("/auth/me", headers=bearer(keys)).status_code == 200


@pytest.mark.parametrize("url", ["/", "/docs", "/openapi.json", "/reports/foo.json",
                                 "/explain/foo.png", "/redoc", "/static/index.html"])
def test_read_requires_auth(site, url):
    c, _, _ = site
    r = c.get(url)
    assert r.status_code == 401 and "Basic" in r.headers["www-authenticate"]


@pytest.mark.parametrize("url", main.UPLOAD_PATHS)
def test_upload_requires_auth_before_parsing(site, url):
    c, _, _ = site
    assert c.post(url, content=b"bad upload").status_code == 401


def test_credentials_and_transport(site):
    c, guard, keys = site
    assert c.get("/health").status_code == 200
    assert c.get("/", auth=("alice", keys["bob"])).status_code == 401
    assert c.get("/", headers={"Authorization": "Basic !!"}).status_code == 401
    assert c.get("/", auth=("alice", keys["alice"])).status_code == 200
    assert c.get("/docs", headers=bearer(keys)).status_code == 200
    assert c.get("/?key=alice:" + keys["alice"]).status_code == 401
    assert c.post("/analyze", auth=("alice", keys["alice"]),
                  headers={"Origin": "https://other.invalid"}).status_code == 403
    assert TestClient(main.app).get("/").status_code == 403
    local = TestClient(main.app, client=("127.0.0.1", 9999))
    assert local.get("/", headers=bearer(keys)).status_code == 200
    guard.keys.clear()
    assert c.get("/", headers=bearer(keys)).status_code == 503


def test_ownership(site, tmp_path, monkeypatch):
    c, _, keys = site
    monkeypatch.setattr(main, "EXPLAIN_DIR", str(tmp_path))
    data = io.BytesIO()
    Image.new("RGB", (256, 256)).save(data, format="PNG")
    response = c.post("/analyse", files={"file": ("test.png", data.getvalue(), "image/png")},
                      headers=bearer(keys))
    assert response.status_code == 200
    body = response.json()
    ident = body["analysis_id"]
    (tmp_path / (ident + ".png")).write_bytes(data.getvalue())
    assert ident in {row["id"] for row in c.get("/history", headers=bearer(keys)).json()}
    assert ident not in {row["id"] for row in c.get("/history", headers=bearer(keys, "bob")).json()}
    assert c.get("/history").status_code == 401
    for url in (body["report"]["html_url"], body["report"]["json_url"], body["report"]["pdf_url"], "/explain/" + ident + ".png"):
        result = c.get(url, headers=bearer(keys))
        assert result.status_code == 200 and "no-store" in result.headers["cache-control"]
        if url.endswith(".pdf"):
            assert result.content.startswith(b"%PDF-") and result.content.rstrip().endswith(b"%%EOF")
            assert result.headers["content-type"] == "application/pdf"
        assert c.get(url, headers=bearer(keys, "bob")).status_code == 404
        assert c.get(url).status_code == 401


def test_limits_and_window_recovery(site):
    c, guard, keys = site
    guard.clock = lambda: 0
    guard.uploads = 1
    assert c.post("/analyze", headers=bearer(keys)).status_code == 422
    r = c.post("/analyse", headers=bearer(keys))
    assert r.status_code == 429 and r.headers["retry-after"] == "60"
    assert c.post("/disarm", headers=bearer(keys, "bob")).status_code == 422
    guard.clock = lambda: 60
    assert c.post("/disarm", headers=bearer(keys)).status_code == 422
    guard.requests = 1
    assert c.get("/", headers=bearer(keys)).status_code == 429
    for _ in range(12):
        assert c.get("/").status_code == 401
    assert c.get("/").status_code == 429
    assert c.get("/health").status_code == 200


def test_capacity_and_recovery(site):
    import threading
    c, guard, keys = site
    guard.slots = threading.BoundedSemaphore(1)
    guard.personal["alice"] = threading.BoundedSemaphore(1)
    with guard.personal["alice"]:
        assert c.post("/analyze", headers=bearer(keys)).status_code == 429
    with guard.slots:
        assert c.post("/analyze", headers=bearer(keys)).status_code == 503
    assert c.post("/analyze", headers=bearer(keys)).status_code == 422


def test_registry_lifecycle(tmp_path, monkeypatch, capsys):
    p = tmp_path / "registry.json"
    monkeypatch.delenv("STEGOSHIELD_KEY_HASHES", raising=False)
    monkeypatch.setattr(manage_access, "KEY_FILE", p)
    monkeypatch.setattr(manage_access, "read_keys", lambda: read_keys(p))
    for action in ("add", "rotate", "remove"):
        monkeypatch.setattr(sys, "argv", ["manage_access", action, "alice"])
        manage_access.main()
        output = capsys.readouterr().out
        keys = read_keys(p)
        if action == "remove":
            assert keys == {}
        else:
            secret = output.split("shown once): ")[1].splitlines()[0]
            assert secret not in p.read_text() and digest(secret) == keys["alice"]
            if action == "rotate":
                assert Access(keys).identify("Bearer alice:" + previous) is None
            previous = secret
    monkeypatch.setenv("STEGOSHIELD_KEY_HASHES", json.dumps({"alice": "bad"}))
    with pytest.raises(ValueError):
        read_keys(p)


def test_mail_control_requires_designated_operator(site, tmp_path, monkeypatch):
    c, _, keys = site
    monkeypatch.setattr(main, "log_dir", str(tmp_path))
    monkeypatch.setenv("STEGOSHIELD_MAIL_OPERATOR", "alice")
    assert c.get("/mail/control", headers=bearer(keys,"bob")).json() == {"enabled":False}
    assert c.post("/mail/control/pause",headers=bearer(keys,"bob")).status_code == 403
    assert c.post("/mail/control/pause",headers=bearer(keys)).json()["paused"]
    status = c.post("/mail/control/poll",headers=bearer(keys)).json()
    assert status["paused"] and status["last_poll"]
    assert not c.post("/mail/control/resume",headers=bearer(keys)).json()["paused"]
