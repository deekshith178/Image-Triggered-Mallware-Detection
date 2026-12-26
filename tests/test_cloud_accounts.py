"""Exercise the Firebase boundary offline. No cloud credentials are needed."""
import io
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import cloud, main
from app.access import Access


@pytest.fixture
def service(monkeypatch):
    class Denied(Exception):
        pass

    auth = SimpleNamespace(verify_id_token=MagicMock(), InvalidIdTokenError=Denied,
                           UserNotFoundError=Denied, UserDisabledError=Denied, RevokedIdTokenError=Denied)
    auth.verify_id_token.return_value = {"uid": "test/user", "email_verified": True}
    provider = cloud.Firebase("demo-only", "x"*30, auth, object(), MagicMock())
    monkeypatch.setattr(main.app.state, "cloud", provider)
    monkeypatch.setattr(main.app.state, "access", Access({}))
    with TestClient(main.app, base_url="https://testserver") as client:
        yield provider, client


TOKEN = {"Authorization": "Bearer test.header.signature"}


def test_private_profile_creation_edit_and_restore(service):
    provider, client = service
    values = {"display_name": "Sample User", "theme": "dark"}
    url = "/profile?initialize=true"
    assert client.post(url, json=values).status_code == 401
    ref = provider.db.collection.return_value.document.return_value
    ref.get.return_value.exists = False
    response = client.post(url, headers=TOKEN, json=values)
    assert response.json() == values
    assert response.headers["cache-control"] == "no-store"
    owner = client.get("/auth/me", headers=TOKEN).json()["username"]
    provider.db.collection.return_value.document.assert_called_with(owner)
    assert set(ref.create.call_args.args[0]) == {"created_at", "updated_at", "theme", "display_name"}
    ref.get.return_value.exists = True
    ref.get.return_value.to_dict.return_value = dict(values, private_field="unrelated")
    edited = {"display_name": "New name", "theme": "light"}
    assert client.post(url, headers=TOKEN, json=edited).json() == values
    ref.update.assert_not_called()
    assert client.post("/profile", headers=TOKEN, json=edited).json() == edited
    assert ref.update.call_args.args[0]["display_name"] == "New name"
    for bad in ({"owner": owner}, {"role": "admin"}, {"theme": "invalid"}, {"display_name": "  "}):
        assert client.post("/profile", headers=TOKEN, json=values | bad).status_code == 422
    assert ref.update.call_count == 1
    provider.auth.verify_id_token.return_value["uid"] = "another-user"
    ref.get.side_effect = RuntimeError("private failure")
    response = client.post(url, headers=TOKEN, json=values)
    assert response.status_code == 503 and "private failure" not in response.text
    assert provider.db.collection.return_value.document.call_args.args[0] != owner


def test_partial_config_fails_closed(monkeypatch):
    monkeypatch.setenv("STEGOSHIELD_FIREBASE_PROJECT", "demo-scanner")
    monkeypatch.delenv("STEGOSHIELD_FIREBASE_WEB_KEY", raising=False)
    with pytest.raises(ValueError):
        cloud.configured()
    monkeypatch.setenv("STEGOSHIELD_FIREBASE_WEB_KEY", "x"*30)
    monkeypatch.setenv("FIREBASE_AUTH_EMULATOR_HOST", "127.0.0.1:9099")
    with pytest.raises(ValueError):
        cloud.configured()


def test_cloud_identity_and_revocation(service):
    provider, client = service
    page = client.get("/", headers={"Accept": "text/html"})
    assert 'data-project="demo-only"' in page.text
    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", auth=("user", "wrong")).status_code == 401
    response = client.get("/auth/me", headers=TOKEN)
    assert response.status_code == 200 and response.json()["username"].startswith("fb.")
    provider.auth.verify_id_token.assert_called_once_with("test.header.signature",
                                                         app=provider.instance, check_revoked=True)
    provider.auth.verify_id_token.return_value["email_verified"] = False
    assert client.get("/history", headers=TOKEN).status_code == 401
    provider.auth.verify_id_token.side_effect = provider.auth.RevokedIdTokenError()
    assert client.get("/history", headers=TOKEN).status_code == 401
    provider.auth.verify_id_token.side_effect = RuntimeError("offline")
    assert client.get("/history", headers=TOKEN).status_code == 503


def test_history_is_scoped_and_minimal(service):
    provider, client = service
    user = client.get("/auth/me", headers=TOKEN).json()["username"]
    records = provider.scans(user)
    image = io.BytesIO()
    Image.new("RGB", (256, 256)).save(image, format="PNG")
    result = client.post("/analyze", headers=TOKEN, files={"file": ("private.png", image.getvalue(), "image/png")})
    assert result.status_code == 200 and result.json()["history_saved"]
    scan = result.json()["analysis_id"]
    item = records.document.return_value.set.call_args.args[0]
    assert set(item) == {"id", "time", "format", "expires", "verdict", "deleteAt"}
    records.order_by.return_value.limit.return_value.stream.return_value = [SimpleNamespace(to_dict=lambda: item)]
    assert client.get("/history", headers=TOKEN).json()[0]["id"] == scan
    provider.auth.verify_id_token.return_value["uid"] = "another"
    other = client.get("/auth/me", headers=TOKEN).json()["username"]
    assert other != user
    assert client.get(result.json()["report"]["pdf_url"], headers=TOKEN).status_code == 404
    assert client.delete("/history/"+scan, headers=TOKEN).status_code == 204
    provider.db.collection.return_value.document.assert_called_with(other)
    assert client.delete("/history/malformed", headers=TOKEN).status_code == 404
    assert not main.app.state.access.active and not main.app.state.access.personal
    records.document.return_value.set.side_effect = RuntimeError("offline")
    fallback = client.post("/analyze", headers=TOKEN, files={"file": ("test.png", image.getvalue(), "image/png")})
    assert fallback.status_code == 200 and fallback.json()["history_saved"] is False
