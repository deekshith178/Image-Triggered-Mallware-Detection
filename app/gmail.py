"""One-worker, opt-in Gmail monitoring for verified Firebase users."""
import asyncio
import base64
import os
import json
import logging
from pathlib import Path
import time
from urllib.parse import quote

import httpx
from fastapi import HTTPException

from app.image_validation import MAX_UPLOAD_BYTES

SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
BASE = "https://gmail.googleapis.com/gmail/v1/users/me/"
TOKEN = "https://oauth2.googleapis.com/token"
ORIGINS = {"http://localhost:8000", "http://127.0.0.1:8000"}
MIME = {"png":"image/png", "jpg":"image/jpeg", "jpeg":"image/jpeg", "bmp":"image/bmp"}


def web_client(path, project):
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Store the OAuth JSON outside the project directory.")
    web = json.loads(path.read_text(encoding="utf-8-sig")).get("web", {})
    if not web.get("client_id") or not web.get("client_secret") or web.get("project_id") != project:
        raise ValueError("Choose a Google Web application OAuth client from this Firebase project.")
    if not ORIGINS.intersection(web.get("javascript_origins", [])):
        raise ValueError("Add http://localhost:8000 as a JavaScript origin and download the client JSON again.")
    return web["client_id"], web["client_secret"]


def images(part):
    if part.get("mimeType", "").startswith("multipart/"):
        for child in part.get("parts", []):
            yield from images(child)
    else:
        name = part.get("filename", "")
        ext = name.rsplit(".", 1)[-1].lower()
        if "." in name and ext in MIME:
            yield ext, part.get("body", {})


async def fetch(client, url, *, token=None, form=None, params=None, limit=2_000_000):
    headers = {"Authorization": "Bearer " + token} if token else {}
    async with client.stream("POST" if form else "GET", url, headers=headers, data=form, params=params) as res:
        if res.status_code == 404 and "/messages/" in url:
            raise FileNotFoundError("Message removed")
        if res.status_code >= 300:
            raise HTTPException(502, "Google rejected the request. Check Gmail API access and reconnect.")
        raw = bytearray()
        async for block in res.aiter_bytes():
            if len(raw) + len(block) > limit:
                raise OverflowError("Gmail response too large")
            raw.extend(block)
        return json.loads(raw) if raw else {}


class Monitor:
    def __init__(self, provider, scan):
        self.provider = provider
        self.vault = provider.vault
        self.scan = scan
        self.client_id = os.getenv("STEGOSHIELD_GMAIL_CLIENT_ID", "").strip()
        self.secret = os.getenv("STEGOSHIELD_GMAIL_CLIENT_SECRET", "").strip()
        path = os.getenv("STEGOSHIELD_GMAIL_OAUTH_FILE")
        if path:
            self.client_id, self.secret = web_client(path, provider.project)
        self.configured = bool(self.client_id and self.secret)
        self.locks = [asyncio.Lock() for _ in range(64)]

    def lock(self, owner):
        return self.locks[hash(owner) % len(self.locks)]

    def status(self, owner):
        info = self.vault.read(owner, "gmail")
        result = {"configured": self.configured, "connected": bool(info),
                  "client_id": self.client_id if self.configured else ""}
        if info:
            result.update({k:info.get(k) for k in ("paused","last","notice","email","checked","alerts")})
            result.update(last_auto_attempt=info.get("last_auto_attempt"),
                          pending_messages=len(set(info.get("pending", [])) | set(info.get("retry", {}))),
                          retry_messages=len(info.get("retry", {})),
                          skipped_total=info.get("skipped_total", 0))
        return result

    @staticmethod
    def mark_skipped(info):
        info["skipped"] = True
        info["skipped_total"] = info.get("skipped_total", 0) + 1

    async def exchange(self, client, **fields):
        return await fetch(client, TOKEN, form=dict(client_id=self.client_id, client_secret=self.secret, **fields))

    async def connect(self, owner, identity, code, origin):
        if not self.configured:
            raise HTTPException(503, "Configure Gmail OAuth on this server first.")
        if origin not in ORIGINS:
            raise HTTPException(403, "Use the local dashboard on port 8000.")
        if self.vault.read(owner, "gmail"):
            raise HTTPException(409, "Disconnect the existing mailbox first.")
        async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
            grant = await self.exchange(client, grant_type="authorization_code", code=code, redirect_uri=origin)
            if SCOPE not in grant.get("scope","").split() or not grant.get("refresh_token"):
                raise HTTPException(400, "Read-only offline access is missing. Remove the app from Google connections and retry.")
            mailbox = await fetch(client, BASE+"profile", token=grant["access_token"])
            email = mailbox["emailAddress"]
            if email.casefold() != (identity.get("email") or "").casefold():
                raise HTTPException(403, "Choose the Gmail address used to sign in to StegoShield.")
            self.vault.save(owner, "gmail", dict(refresh=grant["refresh_token"], email=email, uid=identity["uid"],
                since=int(time.time())+1, paused=False, checked=0, alerts=0, notice="Waiting for the first check."))

    async def disconnect(self, owner):
        info = self.vault.read(owner, "gmail")
        self.vault.remove(owner, "gmail")
        if info:
            try:
                async with httpx.AsyncClient(timeout=8, trust_env=False) as client:
                    await fetch(client,"https://oauth2.googleapis.com/revoke", form={"token":info["refresh"]})
            except Exception:
                return False
        return True

    async def process(self, client, token, owner, info, mid):
        url = BASE+"messages/"+quote(mid, safe="")
        message = await fetch(client, url, token=token, params={"format":"full",
            "fields":"id,internalDate,payload(mimeType,filename,body,parts)"}, limit=6_000_000)
        received = int(message["internalDate"]) // 1000
        if received < info["floor"] or received >= info["end"]:
            return
        if received < info["window_start"] and mid not in info.get("retry", {}):
            return
        start = info.get("offset", 0)
        for index, (ext, body) in enumerate(images(message["payload"])):
            if index < start:
                continue
            if index >= start + 10:
                return False  # Resume this message next poll, keeping the per-check limit.
            try:
                size = int(body.get("size", 0))
                if not 0 < size <= MAX_UPLOAD_BYTES:
                    raise ValueError("Unsupported size")
                if body.get("attachmentId"):
                    body = await fetch(client,url+"/attachments/"+quote(body["attachmentId"],safe=""),
                                       token=token, limit=MAX_UPLOAD_BYTES*2)
                raw = base64.b64decode(body["data"] + "==", altchars=b"-_")
                if len(raw) != size:
                    raise ValueError("Attachment length mismatch")
                verdict = await self.scan(owner, raw, ext, MIME[ext])
                info["checked"] += 1
                info["alerts"] += int(verdict != "CLEAN")
            except (ValueError, KeyError, OverflowError, FileNotFoundError):
                self.mark_skipped(info)
            except HTTPException as exc:
                if exc.status_code not in (400,413,415,422):
                    raise
                self.mark_skipped(info)
            info["offset"] = index+1
            if mid in info.get("retry", {}):
                info["retry"][mid]["offset"] = index+1
            self.vault.save(owner, "gmail", info)
        info["seen"][mid] = received

    async def check(self, owner, manual=False):
        async with self.lock(owner):
            info = self.vault.read(owner, "gmail")
            if not info or info["paused"]:
                return
            if manual:
                now = int(time.time())
                if now - info.get("manual_at", 0) < 15:
                    raise HTTPException(429, "Wait 15 seconds before checking again.")
                info["manual_at"] = now
            else:
                info["last_auto_attempt"] = int(time.time())
            try:
                user = await asyncio.to_thread(self.provider.auth.get_user, info["uid"], app=self.provider.instance)
                if user.disabled or not user.email_verified or (user.email or "").casefold()!=info["email"].casefold():
                    info.update(paused=True, notice="Account changed. Reconnect Gmail.")
                    return
                async with httpx.AsyncClient(timeout=20, trust_env=False) as client:
                    grant = await self.exchange(client, grant_type="refresh_token", refresh_token=info["refresh"])
                    token = grant["access_token"]
                    if "refresh_token" in grant:
                        info["refresh"] = grant["refresh_token"]
                    # Freeze each search window and persist page progress between checks.
                    end = info.setdefault("end", int(time.time())-10)
                    if end <= info["since"]:
                        info.pop("end", None)
                        return
                    # Never look back before opt-in or before a legacy cursor.
                    floor = info.setdefault("floor", info["since"])
                    seen = info.setdefault("seen", {})
                    start = info.setdefault("window_start", max(floor, info["since"] - 600))
                    if "pending" not in info:
                        params = {"q":f'in:inbox has:attachment after:{start-1} before:{end}', "maxResults":100}
                        if info.get("page"):
                            params["pageToken"] = info["page"]
                        page = await fetch(client, BASE+"messages", token=token, params=params)
                        retry = info.setdefault("retry", {})
                        fresh = [m["id"] for m in page.get("messages", []) if m["id"] not in seen]
                        info["pending"] = list(dict.fromkeys([*fresh, *retry]))
                        info["page"] = page.get("nextPageToken")
                    for _ in range(min(10, len(info["pending"]))):
                        mid = info["pending"][0]
                        retry = info.setdefault("retry", {})
                        if mid in retry:
                            info["offset"] = retry[mid]["offset"]
                        try:
                            if mid not in seen and await self.process(client, token, owner, info, mid) is False:
                                if mid in retry:
                                    retry[mid]["offset"] = info["offset"]
                                info["notice"] = "More attachments queued for the next check."
                                return
                        except (OverflowError, FileNotFoundError):
                            self.mark_skipped(info)
                            retry.pop(mid, None)
                        except (HTTPException, httpx.HTTPError, RuntimeError) as exc:
                            logging.getLogger(__name__).warning("Gmail message deferred (%s)", type(exc).__name__)
                            attempts = retry.get(mid, {}).get("attempts", 0) + 1
                            if attempts >= 5:
                                retry.pop(mid, None)
                                seen[mid] = end
                                self.mark_skipped(info)
                            else:
                                retry[mid] = {"offset": info.get("offset", 0), "attempts": attempts}
                        else:
                            retry.pop(mid, None)
                        info["pending"].pop(0)
                        info["offset"] = 0
                        self.vault.save(owner, "gmail", info)
                    if info["pending"]:
                        info["notice"] = "More messages queued for the next check."
                        return
                    del info["pending"]
                    if not info["page"]:
                        info["since"] = info.pop("end")
                        info.pop("window_start")
                        info["seen"] = {key: ts for key, ts in seen.items() if ts >= end - 600}
                    info["last"] = int(time.time())
                    info["notice"] = "Some attachments were skipped." if info.pop("skipped",False) else "Check completed."
                    if info.get("retry"):
                        info["notice"] = f'{len(info["retry"])} message(s) failed. Will retry automatically.'
            except Exception as exc:
                logging.getLogger(__name__).warning("Gmail check failed (%s)", type(exc).__name__)
                info["notice"] = "Check failed. Will retry. If this continues, disconnect and reconnect Gmail."
            finally:
                self.vault.save(owner, "gmail", info)

    async def run(self):
        while True:
            try:
                owners = self.vault.connected()
            except Exception:
                logging.getLogger(__name__).warning("Cannot load Gmail connections")
                owners = []
            for owner in owners:
                try:
                    await self.check(owner)
                except Exception:
                    logging.getLogger(__name__).warning("Gmail monitor unavailable")
            await asyncio.sleep(120)
