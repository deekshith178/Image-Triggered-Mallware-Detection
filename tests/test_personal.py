"""Offline dashboard, private report and Gmail lifecycle verification."""
import asyncio
import base64
import time
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from fastapi.testclient import TestClient

from app import gmail, cloud, account_routes
from fastapi import FastAPI, Request
from app.access import Access, Protect
from app.private_store import Vault

TOKEN = {"Authorization": "Bearer mock.header.signature"}


@pytest.fixture
def server(monkeypatch, tmp_path):
    pytest.importorskip("cryptography.fernet")
    auth = MagicMock()
    auth.verify_id_token.return_value = dict(uid="test", email_verified=True,
        email="test@example.invalid", auth_time=int(time.time()))
    provider = cloud.Firebase("test-only","x"*30,auth,object(),MagicMock())
    provider.vault = Vault("test-only", tmp_path)
    app=FastAPI()
    app.include_router(account_routes.router)

    @app.get("/auth/me")
    def me(request: Request):
        return {"username": request.state.user}

    app.state.cloud=provider
    app.state.access=Access({})
    app.state.backend=None
    app.state.reports=MagicMock()
    app.add_middleware(Protect)
    monkeypatch.delenv("STEGOSHIELD_GMAIL_OAUTH_FILE",raising=False)
    monkeypatch.setenv("STEGOSHIELD_GMAIL_CLIENT_ID","test-client")
    monkeypatch.setenv("STEGOSHIELD_GMAIL_CLIENT_SECRET","client-secret")
    app.state.monitor=gmail.Monitor(provider,None)
    with TestClient(app,base_url="http://127.0.0.1:8000",client=("127.0.0.1",41337),headers=TOKEN) as client:
        yield provider, client


def test_report_after_restart(server, tmp_path):
    provider, client = server
    owner = client.get("/auth/me").json()["username"]
    provider.vault.save(owner,"scan1",{"filename":"sensitive.png"}, time.time()+500)
    provider.vault.save(owner,"expired",{"id":"old"},time.time()-1)
    vault=Vault("test-only",tmp_path)
    assert b"sensitive.png" not in vault.path.read_bytes()
    assert vault.read(owner,"scan1")=={"filename":"sensitive.png"}
    assert vault.read("someone-else","scan1") is None
    assert vault.read(owner,"expired") is None
    vault.remove(owner)
    assert vault.read(owner,"scan1") is None


def test_account_delete_requires_fresh_identity(server):
    provider, client = server
    assert client.delete("/account").status_code == 400
    headers = {"X-Confirm-Delete":"DELETE"}
    provider.auth.verify_id_token.return_value["auth_time"]=1
    assert client.delete("/account",headers=headers).status_code == 403
    provider.auth.delete_user.assert_not_called()
    provider.auth.verify_id_token.return_value["auth_time"]=int(time.time())
    assert client.delete("/account",headers=headers).status_code == 204
    provider.auth.delete_user.assert_called_once_with("test",app=provider.instance)


def test_gmail_cycle(server,monkeypatch):
    provider, client=server
    monitor=client.app.state.monitor
    owner=client.get("/auth/me").json()["username"]
    provider.auth.get_user.return_value=SimpleNamespace(disabled=False,email_verified=True,email="test@example.invalid")
    seen=[]
    email="wrong@example.invalid"
    async def fake(client,url,**kwargs):
        if url==gmail.TOKEN:
            return dict(scope=gmail.SCOPE,access_token="access",refresh_token="private-token")
        if url.endswith("profile"):
            return {"emailAddress":email}
        if url.endswith("messages"):
            return {"messages":[{"id":"one"}]}
        if url.endswith("messages/one"):
            return {"internalDate":int(time.time()*1000)-20000,"payload":{"mimeType":"multipart/mixed","parts":[
                {"filename":"file.txt","body":{"size":3}},
                {"filename":"image.png","body":{"attachmentId":"sample","size":3}}]}}
        if url.endswith("attachments/sample"):
            return {"data":base64.urlsafe_b64encode(b"abc").decode()}
        assert url.endswith("/revoke")
        return {}
    async def scan(user,data,ext,mime):
        seen.append((user,data,ext,mime))
        return "UNCERTAIN"
    monkeypatch.setattr(gmail,"fetch",fake)
    monitor.scan=scan
    headers={"X-Requested-With":"StegoShield","Origin":"http://127.0.0.1:8000"}
    assert client.post("/gmail/connect",json={"code":"mock"}).status_code==400
    assert client.post("/gmail/connect",headers=headers,json={"code":"mock"}).status_code==403
    email="test@example.invalid"
    res=client.post("/gmail/connect",headers=headers,json={"code":"mock"})
    assert res.status_code==200 and "private-token" not in res.text and "client-secret" not in res.text
    assert b"private-token" not in monitor.vault.path.read_bytes()
    data=monitor.vault.read(owner,"gmail")
    data["since"]-=60
    monitor.vault.save(owner,"gmail",data)
    assert client.post("/gmail/pause",json={}).json()["paused"]
    asyncio.run(monitor.check(owner))
    assert not seen
    assert not client.post("/gmail/resume",json={}).json()["paused"]
    asyncio.run(monitor.check(owner))
    asyncio.run(monitor.check(owner))
    assert seen==[(owner,b"abc","png","image/png")]
    assert client.get("/gmail").json()["alerts"]==1
    provider.auth.verify_id_token.return_value["uid"]="second"
    assert not client.get("/gmail").json()["connected"]
    provider.auth.verify_id_token.return_value["uid"]="test"
    assert client.post("/gmail/disconnect",json={}).json()["revoked"]
    assert not monitor.vault.connected()


def test_late_delivery_and_large_message(server, monkeypatch):
    provider, client = server
    monitor = client.app.state.monitor
    owner = client.get("/auth/me").json()["username"]
    email = "test@example.invalid"
    provider.auth.get_user.return_value = SimpleNamespace(disabled=False, email_verified=True, email=email)
    clock = [1000]
    monkeypatch.setattr(gmail, "time", SimpleNamespace(time=lambda: clock[0]))
    monitor.vault.save(owner, "gmail", dict(uid="test", email=email, refresh="mock",
        paused=False, since=900, checked=0, alerts=0))
    ids = ["first"]
    seen = []

    async def fake(client, url, **kwargs):
        if url == gmail.TOKEN:
            return {"access_token":"mock"}
        if url.endswith("/messages"):
            assert "after:899 " in kwargs["params"]["q"]
            return {"messages":[{"id":mid} for mid in ids]}
        mid = url.rsplit("/",1)[1]
        parts = [{"filename":"image.PNG", "body":{"size":1, "data":base64.urlsafe_b64encode(bytes([i])).decode()}}
                 for i in (range(1,13) if mid == "late" else [0])]
        return {"internalDate":950000, "payload":{"mimeType":"multipart/mixed","parts":parts}}

    async def scan(owner, data, ext, mime):
        seen.append(data[0])
        return "CLEAN"

    monkeypatch.setattr(gmail, "fetch", fake)
    monitor.scan = scan
    asyncio.run(monitor.check(owner))
    assert seen == [0]
    ids.append("late")
    clock[0] += 120
    headers = {"X-Requested-With":"StegoShield"}
    assert client.post("/gmail/check", headers=headers, json={}).json()["checked"] == 11
    assert client.post("/gmail/check", headers=headers, json={}).status_code == 429
    for _ in range(2):
        clock[0] += 120
        asyncio.run(monitor.check(owner))
    assert seen == list(range(13))
    assert client.get("/gmail").json()["checked"] == 13


def test_failed_download_does_not_block_next_email(server, monkeypatch):
    provider, client = server
    monitor = client.app.state.monitor
    owner = client.get("/auth/me").json()["username"]
    email = "test@example.invalid"
    provider.auth.get_user.return_value = SimpleNamespace(disabled=False, email_verified=True, email=email)
    clock = [1000]
    monkeypatch.setattr(gmail, "time", SimpleNamespace(time=lambda: clock[0]))
    monitor.vault.save(owner, "gmail", dict(uid="test", email=email, refresh="mock",
        paused=False, since=900, checked=0, alerts=0))
    seen = []

    async def fake(client, url, **kwargs):
        if url == gmail.TOKEN:
            return {"access_token":"mock"}
        if url.endswith("/messages"):
            return {"messages":[{"id":"a"},{"id":"b"}] if clock[0] == 1000 else []}
        if url.endswith("/attachments/2"):
            if clock[0] == 1000:
                raise gmail.httpx.ReadTimeout("offline")
            return {"data":"Yg=="}
        parts = [{"filename":"1.png","body":{"size":1,"data":"YQ==" if url.endswith("/a") else "Yw=="}}]
        if url.endswith("/a"):
            parts.append({"filename":"2.png","body":{"size":1,"attachmentId":"2"}})
        return {"internalDate":950000, "payload":{"mimeType":"multipart/mixed","parts":parts}}

    async def scan(owner, data, ext, mime):
        seen.append(data)
        return "CLEAN"

    monkeypatch.setattr(gmail, "fetch", fake)
    monitor.scan = scan
    asyncio.run(monitor.check(owner))
    assert seen == [b"a", b"c"]
    assert "retry" in monitor.status(owner)["notice"]
    status = client.get("/gmail").json()
    assert status["last_auto_attempt"] == 1000
    assert status["pending_messages"] == status["retry_messages"] == 1
    assert "pending" not in status and "retry" not in status and "seen" not in status
    clock[0] += 120
    asyncio.run(monitor.check(owner))
    assert seen == [b"a", b"c", b"b"]
    assert monitor.status(owner)["notice"] == "Check completed."
    assert monitor.status(owner)["pending_messages"] == 0
