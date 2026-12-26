"""Single-process API credentials, rolling quotas and admission control."""
import base64
import hashlib
import hmac
import ipaddress
import json
import os
import re
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path

from starlette.datastructures import MutableHeaders
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from app.jobs import shared_limit, reserve, release
from uuid import uuid4
from starlette.responses import JSONResponse

from app.config import CORS_ORIGINS, env_int

KEY_FILE = Path(__file__).resolve().parents[1] / ".env.auth.json"
USER = re.compile(r"[A-Za-z0-9_-]{1,48}")


def read_keys(path=KEY_FILE):
    raw = os.getenv("STEGOSHIELD_KEY_HASHES")
    if raw is None:
        if not path.exists():
            return {}
        raw = path.read_text(encoding="utf-8")
    try:
        keys = json.loads(raw)
        if isinstance(keys, dict) and all(
            USER.fullmatch(name) and isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest)
            for name, digest in keys.items()
        ):
            return keys
    except ValueError:
        pass
    raise ValueError("Invalid StegoShield key registry") from None


def digest(secret):
    return hashlib.sha256(secret.encode()).hexdigest()


def local(host):
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Access:
    def __init__(self, keys, clock=time.monotonic):
        self.keys = keys
        self.clock = clock
        self.lock = threading.Lock()
        self.windows = OrderedDict()
        self.uploads = env_int("STEGOSHIELD_UPLOADS_PER_MINUTE", 30, 1, 10000)
        self.requests = env_int("STEGOSHIELD_REQUESTS_PER_MINUTE", 180, 1, 10000)
        self.max_slots = env_int("STEGOSHIELD_MAX_INFLIGHT", 4, 1, 32)
        self.slots = threading.BoundedSemaphore(self.max_slots)
        n = env_int("STEGOSHIELD_USER_INFLIGHT", 2, 1, 32)
        self.user_slots = n
        self.active = {}
        self.personal = {user: threading.BoundedSemaphore(n) for user in keys}

    def identify(self, value):
        scheme, _, value = value.partition(" ")
        try:
            if scheme.lower() == "basic":
                value = base64.b64decode(value, validate=True).decode("ascii")
            elif scheme.lower() != "bearer":
                return None
        except ValueError:
            return None
        name, _, secret = value.partition(":")
        if not USER.fullmatch(name) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", secret):
            return None
        valid = hmac.compare_digest(digest(secret), self.keys.get(name, "0" * 64))
        return name if valid and name in self.keys else None

    def limited(self, key, limit):
        with self.lock:
            now = self.clock()
            q = self.windows.setdefault(key, deque())
            self.windows.move_to_end(key)
            if len(self.windows) > 4096:
                self.windows.popitem(last=False)
            while q and q[0] <= now - 60:
                q.popleft()
            if len(q) >= limit:
                return max(1, int(q[0] + 60 - now + 0.999))
            q.append(now)
            return 0


class Protect:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        path = scope["path"]
        access = request.app.state.access
        peer = request.client.host if request.client else ""
        if path in ("/ready", "/health") and os.getenv("STEGOSHIELD_LOCAL_DIAGNOSTICS") == "1" and not local(peer):
            response = JSONResponse({"detail": "Restricted diagnostics."}, status_code=403)
            return await response(scope, receive, send)
        if request.method == "OPTIONS" or (request.method in ("GET", "HEAD") and
                (path in ("/health", "/ready", "/sw.js", "/manifest.json", "/manifest.webmanifest",
                          "/favicon.ico") or (path.startswith("/static/") and path != "/static/index.html"))):
            return await self.app(scope, receive, send)

        async def reject(status, detail, **headers):
            response = JSONResponse({"detail": detail}, status_code=status,
                                    headers={"Cache-Control": "no-store", **headers})
            await response(scope, receive, send)

        if scope["scheme"] != "https" and not local(peer):
            return await reject(403, "HTTPS required outside loopback.")
        # Only the empty dashboard shell is public. API clients keep the JSON 401.
        if (path == "/" and request.method == "GET" and "text/html" in request.headers.get("accept", "")
                and "authorization" not in request.headers):
            return await self.app(scope, receive, send)
        cloud = getattr(request.app.state, "cloud", None)
        if not access.keys and cloud is None:
            return await reject(503, "No accounts configured. Run python -m tools.manage_access add USER.")
        origin = request.headers.get("origin")
        trusted_token_origin = (origin in CORS_ORIGINS and
                                request.headers.get("authorization", "").lower().startswith("bearer "))
        if request.method not in ("GET", "HEAD") and not trusted_token_origin and (
                (origin and origin != f"{scope['scheme']}://{request.headers.get('host')}")
                or request.headers.get("sec-fetch-site") == "cross-site"):
            return await reject(403, "Cross-site submission refused.")
        values = request.headers.getlist("authorization")
        user = None
        backend = request.app.state.backend

        async def limited(key, cap):
            if backend is None:
                return access.limited(key, cap)
            try:
                return await run_in_threadpool(shared_limit, backend.redis, key, cap)
            except Exception:
                return -1

        if len(values) == 1:
            if cloud is None:
                user = access.identify(values[0])
            else:
                if await limited(("token_checks", peer), 360):
                    return await reject(429, "Too many authentication requests.")
                try:
                    user = await run_in_threadpool(cloud.identify, values[0], scope.setdefault("state", {}))
                except Exception:
                    return await reject(503, "Identity provider unavailable.")
        if not user:
            wait = await limited(("invalid", peer), 12)
            if wait < 0:
                return await reject(503, "Rate limiter unavailable.")
            if wait:
                return await reject(429, "Too many failed requests.", **{"Retry-After": str(wait)})
            if cloud is not None or path == "/auth/me":
                return await reject(401, "Check your username and password.")
            return await reject(401, "Authentication required.",
                                **{"WWW-Authenticate": 'Basic realm="StegoShield"'})
        scope.setdefault("state", {})["user"] = user
        upload = request.method == "POST"
        wait = await limited(("requests", user), access.requests)
        if not wait and upload:
            wait = await limited(("uploads", user), access.uploads)
        if wait < 0:
            return await reject(503, "Rate limiter unavailable.")
        if wait:
            return await reject(429, "Request quota reached.", **{"Retry-After": str(wait)})

        async def private(message):
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["cache-control"] = "no-store"
            await send(message)

        if not upload:
            return await self.app(scope, receive, private)
        if backend is not None:
            token = uuid4().hex
            try:
                full = await run_in_threadpool(reserve, backend.redis, user, token,
                                               access.user_slots, access.max_slots)
            except Exception:
                return await reject(503, "Upload capacity unavailable.")
            if full:
                return await reject(429 if full == 1 else 503, "Uploads at capacity.",
                                    **{"Retry-After": "2"})
            try:
                return await self.app(scope, receive, private)
            finally:
                try:
                    await run_in_threadpool(release, backend.redis, user, token)
                except Exception:
                    # A dropped connection cannot permanently consume a reservation.
                    pass
        with access.lock:
            personal = access.personal.setdefault(user, threading.BoundedSemaphore(access.user_slots))
            acquired = personal.acquire(blocking=False)
            if acquired and cloud is not None:
                access.active[user] = access.active.get(user, 0) + 1
        if not acquired:
            return await reject(429, "Too many active uploads.", **{"Retry-After": "2"})
        try:
            if not access.slots.acquire(blocking=False):
                return await reject(503, "Scan capacity reached.", **{"Retry-After": "2"})
            try:
                await self.app(scope, receive, private)
            finally:
                access.slots.release()
        finally:
            with access.lock:
                personal.release()
                if cloud is not None:
                    access.active[user] -= 1
                    if not access.active[user]:
                        del access.active[user]
                        del access.personal[user]
