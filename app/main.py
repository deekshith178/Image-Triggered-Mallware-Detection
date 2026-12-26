"""
FastAPI application providing multi-branch steganography detection, Grad-CAM explainability,
web frontend dashboard, and healthcheck endpoints according to deployment.md specifications.
"""

from contextlib import asynccontextmanager, suppress
from logging.handlers import RotatingFileHandler
import asyncio
import hashlib
import os
import re
import sys
import time
import logging
import threading
from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request, Query
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Grad-CAM overlays are written here by the detector and served by /explain/{id}.png.
# Resolved against the project root, not the process CWD, so the endpoint works regardless
# of where uvicorn was launched from.
EXPLAIN_DIR = os.path.join(PROJECT_ROOT, "app", "explain", "output")

# request_id goes into a filesystem path, so it is restricted to characters that cannot
# escape EXPLAIN_DIR. FastAPI's default path converter excludes literal '/', but a
# percent-encoded separator survives routing and is decoded before use.
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

ALLOWED_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.pgm')

# Declared content types that are never accepted, whatever the file name says. The bytes are
# decoded and validated regardless; this only refuses obviously wrong or active content early.
REJECTED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "image/svg+xml",
                          "application/javascript", "text/javascript", "application/pdf")
MAX_FILENAME_LENGTH = 1024  # raw client value; the stored display name is capped at 255

from app import config

# --- Request Logging Setup (deployment.md §7) ---
log_dir = config.LOG_DIR if os.path.isabs(config.LOG_DIR) else os.path.join(PROJECT_ROOT, config.LOG_DIR)
os.makedirs(log_dir, exist_ok=True)
request_logger = logging.getLogger("stegoshield.requests")
request_logger.setLevel(logging.INFO)
_handler = RotatingFileHandler(os.path.join(log_dir, "requests.log"), maxBytes=5_000_000, backupCount=4, encoding="utf-8")
_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
request_logger.addHandler(_handler)

from app import reports, access, jobs, cloud
from app.gmail import Monitor
from app.account_routes import router as account_router
from app.ensemble import decision_policy as dp
from app.ensemble.fusion import EnsembleDetector, ExplainUnavailable, NoValidDetectorError
from app.explain.localization import LocalizationUnavailable
from app.image_validation import MAX_UPLOAD_BYTES, ImageValidationError, validate_image_bytes

def prune_reports():
    report_store.purge()
    if app.state.cloud and getattr(app.state.cloud, "vault", None):
        app.state.cloud.vault.purge()
    reports.prune_expired_files(EXPLAIN_DIR, reports.RETENTION_SECONDS)


async def clean_periodically():
    while True:
        try:
            await run_in_threadpool(prune_reports)
        except Exception:
            request_logger.warning("Could not prune expired reports")
        await asyncio.sleep(min(300, max(10, reports.RETENTION_SECONDS)))


@asynccontextmanager
async def lifespan(application):
    cleanup = asyncio.create_task(clean_periodically())
    provider = application.state.cloud
    monitor = Monitor(provider, scan_attachment) if provider and provider.vault else None
    application.state.monitor = monitor
    worker = asyncio.create_task(monitor.run()) if monitor and monitor.configured else None
    try:
        yield
    finally:
        if worker:
            worker.cancel()
            with suppress(asyncio.CancelledError):
                await worker
        cleanup.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup


app = FastAPI(
    lifespan=lifespan,
    title=reports.APP_NAME,
    description="Detect hidden data in images and statically triage recovered payloads.",
    version="1.0.0"
)

# CORS is off unless STEGOSHIELD_CORS_ORIGINS lists origins: the dashboard is served by this
# app, so it never needs cross-origin access. The previous wildcard origin with credentials
# let any web page call the API from a visitor's browser. No cookies are
# used, so credentials are never allowed.
if config.CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "Authorization"],
    )

# Global singleton EnsembleDetector instance (checkpoint paths: STEGOSHIELD_SPATIAL_MODEL,
# STEGOSHIELD_JPEG_MODEL)
detector = EnsembleDetector(spatial_model_path=config.SPATIAL_MODEL_PATH,
                            jpeg_model_path=config.JPEG_MODEL_PATH,
                            robust_spatial_model_path=config.ROBUST_SPATIAL_MODEL_PATH,
                            locator_model_path=config.LOCATOR_MODEL_PATH,
                            jpeg_dctr_model_path=config.JPEG_DCTR_MODEL_PATH,
                            jpeg_cnn_model_path=config.JPEG_CNN_MODEL_PATH)

# One analysis or Grad-CAM pass at a time: the cached models are shared, and Grad-CAM
# attaches hooks to them. The work runs in a worker thread so the event loop (and with it
# /health and /ready) keeps answering while an image is being scored.
_MODEL_LOCK = threading.Lock()


def _with_model_lock(fn, *args, **kwargs):
    with _MODEL_LOCK:
        return fn(*args, **kwargs)

# Analysis records in the memory cache. Firebase mode also archives reports locally
# (app/reports.py, docs/analysis_reports.md). Image bytes are never stored.
report_store = reports.ReportStore()
app.state.reports = report_store
app.include_router(account_router)

# Mount static directory if it exists
static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


UPLOAD_PATHS = ("/jobs", "/analyze", "/analyse", "/report", "/explain/tile", "/localize", "/share-target", "/disarm")
# Multipart framing (boundaries, part headers) on top of the file itself.
MULTIPART_OVERHEAD = 64 * 1024


def _max_request_body() -> int:
    # Read at call time so the limit follows the module globals (and test overrides).
    return MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD


# Sent on every response. The dashboard is not meant to be framed by other sites.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "X-Frame-Options": "DENY",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


def _too_large_detail() -> str:
    return f"File is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit."


class UploadBodyLimit:
    """
    Cap the bytes read from an upload request body, including chunked bodies that send no
    Content-Length. Without this the multipart parser spools an unbounded body to a temp
    file before the endpoint's own size check runs.
    """

    def __init__(self, asgi_app, paths=UPLOAD_PATHS):
        self.app = asgi_app
        self.paths = set(paths)

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope.get("method") != "POST"
                or scope.get("path") not in self.paths):
            await self.app(scope, receive, send)
            return
        received = 0
        limit = _max_request_body()

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # FastAPI re-raises HTTPException from body parsing, so this becomes a
                    # 413 response rather than a generic parse error.
                    raise HTTPException(status_code=413, detail=_too_large_detail())
            return message

        await self.app(scope, limited_receive, send)


app.add_middleware(UploadBodyLimit)
app.state.backend = jobs.configured()
app.state.cloud = cloud.configured()
if app.state.cloud is not None and app.state.backend is not None:
    raise RuntimeError("Choose Firebase history or the PostgreSQL queue, not both.")
app.state.access = access.Access({} if app.state.cloud else access.read_keys())
app.add_middleware(access.Protect)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Lightweight request logger: timestamp, method, path, status, latency."""
    start = time.time()
    # Refuse an oversized upload from its declared length, before the body is parsed.
    if request.method == "POST" and request.url.path in UPLOAD_PATHS:
        try:
            declared = int(request.headers.get("content-length", "0"))
        except ValueError:
            declared = 0
        if declared > _max_request_body():
            request_logger.info(f"{request.method} {request.url.path} | status=413 | declared={declared}")
            return JSONResponse(status_code=413, content={"detail": _too_large_detail()},
                                headers=SECURITY_HEADERS)
    response = await call_next(request)
    for name, value in SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    # Dashboard files: revalidate on every load (a cheap 304 via ETag) so a browser without the
    # service worker never pairs new HTML with a heuristically cached old stylesheet or script.
    if request.url.path.startswith("/static/"):
        response.headers.setdefault("Cache-Control", "no-cache")
    if request.url.scheme == "https":
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    latency_ms = int((time.time() - start) * 1000)
    request_logger.info(f"{request.method} {request.url.path} | status={response.status_code} | {latency_ms}ms")
    return response


@app.get("/auth/me", tags=["Account"])
async def account(request: Request):
    return {"username": request.state.user}


def _mail_owner(request):
    name = os.getenv("STEGOSHIELD_MAIL_OPERATOR")
    return bool(name and request.app.state.cloud is None and request.state.user == name)


def _mail_status(request):
    if not _mail_owner(request):
        return {"enabled": False}
    return {"enabled": True,
            "paused": os.path.exists(os.path.join(log_dir, "mail.paused")),
            "last_poll": getattr(request.app.state, "mail_poll", None)}


@app.get("/mail/control", tags=["Account"])
async def mail_status(request: Request):
    return _mail_status(request)


@app.post("/mail/control/{action}", tags=["Account"])
async def mail_control(request: Request, action: str):
    if not _mail_owner(request):
        raise HTTPException(403, "Mail operator required.")
    pause = os.path.join(log_dir, "mail.paused")
    if action == "poll":
        request.app.state.mail_poll = reports.utc_now_iso()
    elif action == "pause":
        with open(pause, "a", encoding="utf-8"):
            pass
    elif action == "resume":
        with suppress(FileNotFoundError):
            os.remove(pause)
    else:
        raise HTTPException(404, "Unknown action.")
    return _mail_status(request)


@app.post("/profile", tags=["Account"])
async def user_profile(request: Request, profile: cloud.Profile, initialize: bool = False):
    """Read or create on sign-in. Only an explicit save may update an existing profile."""
    store = request.app.state.cloud
    if store is None:
        raise HTTPException(404, "Profiles require Firebase.")
    return await _storage(store.profile, request.state.user, profile.model_dump(), initialize)


@app.get("/history", tags=["Account"])
async def scan_history(request: Request):
    store = request.app.state.cloud
    if not store:
        if request.app.state.backend:
            rows = await _storage(request.app.state.backend.history, request.state.user)
            return [{"id": row["analysis_id"], "time": row["created_at"], "verdict": row["verdict"]}
                    for row in rows if row.get("state") == "completed"]
        return report_store.history(request.state.user)
    return await _storage(store.history, request.state.user)


@app.delete("/history/{scan}", status_code=204, tags=["Account"])
async def forget_scan(request: Request, scan: str):
    store = request.app.state.cloud
    if not store or not reports.ANALYSIS_ID_RE.fullmatch(scan):
        raise HTTPException(404, "History entry unavailable.")
    await _storage(store.delete, request.state.user, scan)
    report_store.forget(request.state.user, scan)
    return Response(status_code=204)


@app.get("/", response_class=HTMLResponse, tags=["Dashboard"])
async def read_dashboard():
    """Serve the image analysis dashboard."""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            page = f.read()
            if app.state.cloud:
                provider = app.state.cloud
                page = page.replace('<html lang="en"', f'<html lang="en" data-project="{provider.project}" data-web-key="{provider.key}"', 1)
            return HTMLResponse(content=page, headers={"Cache-Control": "no-store", "Vary": "Accept, Authorization"})
    return HTMLResponse(content=f"<h1>{reports.APP_NAME}</h1><p>Visit <a href='/docs'>/docs</a> for Swagger UI.</p>")

@app.get("/manifest.webmanifest", include_in_schema=False)
@app.get("/manifest.json", include_in_schema=False)
async def get_manifest():
    """Serve the Web App Manifest for PWA installation."""
    manifest_path = os.path.join(static_dir, "manifest.webmanifest")
    if os.path.isfile(manifest_path):
        return FileResponse(manifest_path, media_type="application/manifest+json")
    raise HTTPException(status_code=404, detail="Manifest not found")


@app.get("/sw.js", include_in_schema=False)
async def get_service_worker():
    """Serve the PWA Service Worker with root scope permissions."""
    sw_path = os.path.join(static_dir, "sw.js")
    if os.path.isfile(sw_path):
        return FileResponse(
            sw_path,
            media_type="application/javascript",
            headers={"Service-Worker-Allowed": "/"}
        )
    raise HTTPException(status_code=404, detail="Service worker not found")


@app.get("/favicon.ico", include_in_schema=False)
async def get_favicon():
    """Serve favicon."""
    fav_path = os.path.join(static_dir, "icons", "favicon.ico")
    if os.path.isfile(fav_path):
        return FileResponse(fav_path, media_type="image/x-icon")
    raise HTTPException(status_code=404, detail="Favicon not found")


@app.post("/share-target", tags=["PWA"])
async def share_target_endpoint(file: UploadFile = File(None)):
    """Fallback handler for Web Share Target if Service Worker is not active yet."""
    return HTMLResponse(
        content="<!doctype html><script>window.location.replace('/?shared=true');</script>",
        status_code=200
    )



def _checkpoint_path(model_path: str) -> str:
    return model_path if os.path.isabs(model_path) else os.path.join(PROJECT_ROOT, model_path)


@app.get("/health", tags=["Health"])
async def health_check():
    """
    Liveness: the API process is up and answering. Always 200 while the process runs.

    `models` says whether each checkpoint file is *present* ("loaded" is kept as the value
    for backward compatibility; it does not mean the file was deserialised). GET /ready
    reports model readiness and actually loads the checkpoint. Without the presence flags, a
    service running in degraded mode (deep branch excluded from fusion) would look identical
    to a healthy one until someone posted an image.
    """
    spatial_ok = os.path.isfile(_checkpoint_path(detector.spatial_model_path))
    jpeg_ok = os.path.isfile(_checkpoint_path(detector.jpeg_model_path))
    dctr_path = getattr(detector, "jpeg_dctr_model_path", None)
    dctr_state = ("not_configured" if not dctr_path
                  else "loaded" if os.path.isfile(_checkpoint_path(dctr_path)) else "missing")
    cnn_path = getattr(detector, "jpeg_cnn_model_path", None)
    cnn_state = ("not_configured" if not cnn_path
                 else "loaded" if os.path.isfile(_checkpoint_path(cnn_path)) else "missing")
    jpeg_rule = _jpeg_rule_state()

    def rule_note(name, det):
        rules = [r for r in jpeg_rule["rules"] if r["detector"] == det]
        if not rules:
            return f"{name}: display-only; its score is shown with JPEG results and is never part of the verdict"
        r = rules[0]
        return (f"{name}: its score decides {r['scope_text']} "
                + ("(STEGO DETECTED, NO STEGO DETECTED or UNCERTAIN)" if r["can_flag"]
                   else "(NO STEGO DETECTED or UNCERTAIN, never STEGO DETECTED)")
                + "; for other JPEGs it is shown for information only")
    dctr_note = rule_note("DCTR JPEG detector", "dctr")
    cnn_note = rule_note("JPEG CNN detector (EfficientNet)", "cnn")
    jpeg_note = ("JPEGNet (old JPEG CNN branch) not trained: no checkpoint exists; "
                 + ("JPEGs outside every JPEG rule's scope are UNCERTAIN" if jpeg_rule["enabled"]
                    else "so JPEG verdicts are UNCERTAIN"))

    return {
        "status": "ok",
        "version": "1.0.0",
        "degraded": not spatial_ok,
        "models": {
            "spatial_dl": "loaded" if spatial_ok else "missing",
            "jpeg_dl": "loaded" if jpeg_ok else "missing",
            "jpeg_dctr": dctr_state,
            "jpeg_cnn": cnn_state,
        },
        # Plain-language meaning of the JPEG entries: a missing JPEG CNN is the expected state.
        "model_notes": {
            "jpeg_dl": "JPEG CNN checkpoint present" if jpeg_ok else jpeg_note,
            "jpeg_dctr": dctr_note,
            "jpeg_cnn": cnn_note,
        },
        "background_jobs": app.state.backend is not None,
        "limits": {"max_upload_bytes": MAX_UPLOAD_BYTES},
        "decision_policy": _policy_state(),
        "readiness_url": "/ready",
    }


def _jpeg_rule_state() -> dict:
    """The JPEG rules in force: which detector decides which JPEGs, and whether it may flag."""
    policy, _ = detector.current_policy()
    rules = []
    for r in dp._jpeg_rules(policy):
        rules.append({"name": r["name"], "detector": r["detector"], "scope": dict(r["scope"]),
                      "scope_text": dp._scope_text(r),
                      "can_flag": bool(r["decides_stego"]),
                      "flag_qualities": r.get("stego_qualities"),
                      "lines": r.get("by_quality") or {"all": {"stego": r["stego"], "clean": r["clean"]}}})
    flat = policy.jpeg_stego_threshold is not None
    return {"enabled": bool(rules), "can_flag": any(r["can_flag"] for r in rules),
            # the flat (DCTR) rule's facts, kept for older clients
            "clean_below": policy.jpeg_clean_threshold if flat else None,
            "scope": dict(policy.jpeg_scope) if flat else (rules[0]["scope"] if rules else None),
            "rules": rules}


def _policy_state() -> dict:
    """The final-verdict policy in force (app/ensemble/decision_policy.py), without paths."""
    policy, problem = detector.current_policy()
    state = {"name": policy.name,
             "stego_threshold": policy.stego_threshold,
             "clean_threshold": policy.clean_threshold,
             "thresholds_source": policy.thresholds_source,
             "tied_to_checkpoint": policy.spatial_model_sha256 is not None,
             # False: STEGO DETECTED needs payload evidence; a high score alone gives UNCERTAIN.
             "score_alone_can_flag": policy.band_decides_stego,
             "upscaling_check": {"enabled": bool(policy.abstain_on_unsupported_input
                                                 and policy.abstain_on_resampled_input),
                                 "threshold": policy.resampling_threshold},
             # DCTR JPEG rule (abstain-v4); can_flag false: it says NO STEGO or UNCERTAIN only.
             "jpeg_rule": _jpeg_rule_state()}
    if problem:
        state["problem"] = problem
    return state


# Failed loads are remembered per (path, size, mtime) so a broken checkpoint is not re-read
# on every readiness probe; replacing the file clears the entry.
_LOAD_FAILURES: dict = {}


def _model_state(model_path: str, loader) -> dict:
    """Load (or reuse the cached) model and describe the outcome without exposing paths."""
    path = _checkpoint_path(model_path)
    try:
        st = os.stat(path)
    except OSError:
        return {"state": "missing", "detail": "no checkpoint file"}
    key = (os.path.normcase(path), st.st_size, st.st_mtime_ns)
    if key in _LOAD_FAILURES:
        return {"state": "failed", "detail": _LOAD_FAILURES[key]}
    try:
        _model, _device, weights_loaded = loader(model_path)
    except Exception as e:
        request_logger.exception(f"readiness: loading {os.path.basename(path)} failed")
        detail = (f"checkpoint could not be loaded ({type(e).__name__}); "
                  "details are in the server log")
        _LOAD_FAILURES[key] = detail
        return {"state": "failed", "detail": detail}
    if not weights_loaded:
        # An untrained network was cached before the file appeared.
        return {"state": "restart_required",
                "detail": "checkpoint appeared after start-up; restart the service to load it"}
    return {"state": "loaded"}


def _readiness() -> dict:
    from app.jpeg_dl.dctr_detector import load_model as load_dctr_model
    from app.jpeg_dl.predict import load_jpeg_model
    from app.spatial_dl.predict import load_spatial_model
    from app.jpeg_dl.cnn_detector import load_model as load_cnn_model
    dctr_path = getattr(detector, "jpeg_dctr_model_path", None)
    cnn_path = getattr(detector, "jpeg_cnn_model_path", None)
    with _MODEL_LOCK:
        spatial = _model_state(detector.spatial_model_path, load_spatial_model)
        jpeg = _model_state(detector.jpeg_model_path, load_jpeg_model)
        dctr = (_model_state(dctr_path, lambda p: (load_dctr_model(_checkpoint_path(p)), None, True))
                if dctr_path else {"state": "not_configured"})
        cnn = (_model_state(cnn_path, lambda p: (load_cnn_model(_checkpoint_path(p)), None, True))
               if cnn_path else {"state": "not_configured"})
    spatial["required"] = config.REQUIRE_SPATIAL_MODEL
    jpeg["required"] = False
    deciding = {r["detector"] for r in _jpeg_rule_state()["rules"]}
    dctr.update(required=False, display_only="dctr" not in deciding)
    cnn.update(required=False, display_only="cnn" not in deciding)
    ready = spatial["state"] == "loaded" or not config.REQUIRE_SPATIAL_MODEL
    return {
        "ready": ready,
        "degraded": spatial["state"] != "loaded",
        "models": {"spatial_dl": spatial, "jpeg_dl": jpeg, "jpeg_dctr": dctr, "jpeg_cnn": cnn},
        "note": ("Statistical detectors need no checkpoint. Without the spatial model the "
                 "service answers in degraded mode (deep branch excluded from fusion)."),
    }


@app.get("/ready", tags=["Health"])
async def readiness_check():
    """
    Readiness: whether the models needed for a full analysis are loaded.

    Loads the spatial checkpoint on first call (restricted unpickling, app/checkpoints.py).
    Returns 503 while it is missing, fails to load, or needs a restart, unless
    STEGOSHIELD_REQUIRE_SPATIAL_MODEL=false. The JPEG CNN and the display-only DCTR JPEG
    detector are reported but never required (no JPEG CNN checkpoint has been trained).
    GET /health is the liveness check.
    """
    body = await run_in_threadpool(_readiness)
    if app.state.backend is not None:
        try:
            available = await run_in_threadpool(app.state.backend.ready)
        except Exception:
            available = False
        body["background_ready"] = available
        body["ready"] = body["ready"] and available
    return JSONResponse(status_code=200 if body["ready"] else 503, content=body,
                        headers={"Cache-Control": "no-store"})


async def _read_upload(file: UploadFile) -> bytes:
    """Read at most MAX_UPLOAD_BYTES + 1 bytes, so an oversized body is never held whole."""
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=_too_large_detail())
    return contents


def _check_declared_type(file: UploadFile) -> None:
    # content_type and filename are both optional in multipart bodies, so neither can be
    # dereferenced directly — a client that omits them should get a 400, not a 500.
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    filename = file.filename or ""
    if len(filename) > MAX_FILENAME_LENGTH or "\x00" in filename:
        raise HTTPException(status_code=400, detail="Invalid file name.")
    if content_type in REJECTED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail=(
            f"Content type '{content_type}' is not a supported image format."))
    if not content_type.startswith("image/") and not filename.lower().endswith(ALLOWED_EXTS):
        raise HTTPException(status_code=400, detail="Invalid file type. Upload a valid image file (PNG, JPEG, BMP).")


async def _run_analysis(file: UploadFile) -> dict:
    """
    Validate, analyse and describe one upload. Returns the analysis record that reports are
    built from. The uploaded bytes go out of scope when this returns; only their hash, size
    and decoded properties are kept.
    """
    started = time.perf_counter()
    received = time.time()
    _check_declared_type(file)
    contents = await _read_upload(file)
    try:
        img = validate_image_bytes(contents)
    except ImageValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail)

    upload = reports.describe_upload(file.filename or "", file.content_type or "", contents, img)
    # The display-only DCTR detector re-decodes a JPEG's luma and reads its quantisation
    # table, so JPEG bytes stay in memory until the analysis returns (never stored).
    jpeg_bytes = contents if (img.format or "").upper() == "JPEG" else None
    del contents
    analysis_id = reports.new_analysis_id()

    try:
        result = await run_in_threadpool(_with_model_lock, detector.analyze, img,
                                         request_id=analysis_id, jpeg_bytes=jpeg_bytes)
    except NoValidDetectorError:
        request_logger.exception(f"analysis {analysis_id}: no usable detector")
        raise HTTPException(status_code=503, detail=(
            f"No detector produced a usable score, so no verdict was formed (analysis "
            f"{analysis_id}). Check /health for missing models."))
    except Exception:
        # Details (which may include server paths) go to the server log only.
        request_logger.exception(f"analysis {analysis_id}: detector failure")
        raise HTTPException(status_code=500, detail=(
            f"Steganography detection failed because of an internal error (analysis {analysis_id})."))
    finally:
        jpeg_bytes = None
        reports.prune_expired_files(EXPLAIN_DIR, reports.RETENTION_SECONDS)

    result = reports.redact_paths(result)
    result["assessment"] = reports.build_assessment(result)
    return {
        "analysis_id": analysis_id,
        "analysed_at_utc": reports.utc_now_iso(received),
        "duration_ms": int((time.perf_counter() - started) * 1000),
        "input": upload,
        "analysis": result,
        "models": reports.redact_paths(reports.model_inventory(detector)),
        "dataset_provenance": reports.dataset_provenance(),
        "retention": {"policy": reports.retention_policy_text(),
                      "retention_seconds": reports.RETENTION_SECONDS,
                      "max_records": reports.MAX_RECORDS},
    }


@app.post("/analyze", tags=["Detection"])
async def analyze_image(request: Request, file: UploadFile = File(...)):
    """
    Analyze uploaded image for steganographic content using multi-branch ensemble.

    Accepts PNG, JPEG, BMP and PGM/PPM with 8-bit samples (decoded format, not the
    extension, decides), up to app.image_validation.MAX_UPLOAD_BYTES. 16-bit, bilevel and
    float images, other formats (GIF, TIFF, WebP, ...) and images over
    app.image_validation.MAX_PIXELS are rejected with 400/413/415. See
    docs/supported_inputs.md.

    The response adds `analysis_id`, `input` (SHA-256, size, format, dimensions),
    `assessment` (verdict label, detector rows, thresholds, limitations) and `report`
    (download links valid for the retention period; docs/analysis_reports.md).
    """
    if request.app.state.backend is not None:
        job = await _submit(request, file)
        if "respond-async" in request.headers.get("prefer", "").lower():
            return _accepted(job)
        # Preserve the scanner and legacy HTTP contract without doing inference here.
        deadline = time.monotonic() + 100
        while time.monotonic() < deadline:
            await asyncio.sleep(0.5)
            row = await _lookup(request, job)
            if row["state"] == "completed":
                return _result(row["record"], row["expiry"])
            if row["state"] == "failed":
                raise HTTPException(503, row["error"])
        raise HTTPException(504, "Job still pending.", headers={"Location": "/jobs/" + job})
    record = await _run_analysis(file)
    return await save_scan(request.app.state.cloud, request.state.user, record)


async def save_scan(provider, owner, record, source="upload"):
    expires = report_store.put(record["analysis_id"], record, owner=owner)
    if provider and provider.vault:
        expiry = time.time() + 30 * 86400
        original = record["retention"]
        record["retention"] = dict(original, policy="Encrypted report on this host for 30 days. Uploaded files are not retained.",
                                   retention_seconds=30 * 86400)
        try:
            await run_in_threadpool(provider.vault.save, owner, record["analysis_id"], record, expiry)
            expires = expiry
        except Exception:
            record["retention"] = original
            request_logger.warning("Report archive unavailable")
    result = _result(record, expires)
    if provider:
        result["source"] = source
        try:
            await run_in_threadpool(provider.record, owner, result)
            result["history_saved"] = True
        except Exception:
            request_logger.warning("History write failed")
            result["history_saved"] = False
    return result


def _result(record, expires):
    analysis_id = record["analysis_id"]
    result = dict(record["analysis"])
    result.update(
        analysis_id=analysis_id,
        request_id=analysis_id,
        analysed_at_utc=record["analysed_at_utc"],
        duration_ms=record["duration_ms"],
        input=record["input"],
        report={
            "html_url": f"/reports/{analysis_id}.html",
            "json_url": f"/reports/{analysis_id}.json",
            "pdf_url": f"/reports/{analysis_id}.pdf",
            "expires_at_utc": reports.utc_now_iso(expires),
            "retention": record["retention"]["policy"],
        },
    )
    return result


async def _storage(call, *args):
    try:
        return await run_in_threadpool(call, *args)
    except jobs.QueueFull:
        raise HTTPException(429, "Scan queue full.", headers={"Retry-After": "5"}) from None
    except Exception as exc:
        request_logger.error("Background service unavailable (%s)", type(exc).__name__)
        raise HTTPException(503, "Background service unavailable.", headers={"Retry-After": "5"}) from None


def _backend(request):
    backend = request.app.state.backend
    if backend is None:
        raise HTTPException(503, "Background processing is not configured.")
    return backend


async def _submit(request, file):
    backend = _backend(request)
    _check_declared_type(file)
    data = await _read_upload(file)
    try:
        image = await run_in_threadpool(validate_image_bytes, data)
        image.close()
    except ImageValidationError as exc:
        raise HTTPException(exc.status_code, exc.detail) from None
    return await _storage(backend.enqueue, request.state.user, file.filename or "",
                          file.content_type or "", data)


def _accepted(job):
    url = "/jobs/" + job
    return JSONResponse({"id": job, "state": "queued", "status_url": url}, status_code=202,
                        headers={"Location": url, "Retry-After": "1"})


async def _lookup(request, job):
    if not re.fullmatch("[0-9a-f]{32}", job):
        raise HTTPException(404, "Job not found.")
    row = await _storage(_backend(request).status, request.state.user, job)
    if row is None:
        raise HTTPException(404, "Job not found.")
    return row


@app.post("/jobs", status_code=202, tags=["Background"])
async def submit_job(request: Request, file: UploadFile = File(...)):
    return _accepted(await _submit(request, file))


@app.get("/jobs", tags=["Background"])
async def list_jobs(request: Request):
    return await _storage(_backend(request).history, request.state.user)


@app.get("/jobs/{job_id}", tags=["Background"])
async def job_status(request: Request, job_id: str):
    row = await _lookup(request, job_id)
    if row["state"] == "completed":
        return {"id": job_id, "state": "completed", "result": _result(row["record"], row["expiry"])}
    return {"id": job_id, "state": row["state"], "error": row["error"]}


@app.post("/analyse", tags=["Detection"])
async def analyse_image(request: Request, file: UploadFile = File(...)):
    """Alias for POST /analyze (British spelling per deployment.md contract)."""
    return await analyze_image(request, file)


REPORT_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    # The HTML report is static: no scripts, only inline styles and embedded PNG data.
    "Content-Security-Policy": ("default-src 'none'; img-src data:; style-src 'unsafe-inline'; "
                                "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
}


def _report_response(record: dict, fmt: str) -> Response:
    report = reports.build_report(record)
    filename = reports.report_filename(record["analysis_id"], fmt)
    headers = {**REPORT_HEADERS, "Content-Disposition": f'attachment; filename="{filename}"'}
    if fmt == "pdf":
        from app.pdf_report import render
        return Response(render(report), media_type="application/pdf", headers=headers)
    if fmt == "json":
        return Response(reports.render_json(report), media_type="application/json", headers=headers)
    return Response(reports.render_html(report), media_type="text/html; charset=utf-8",
                    headers=headers)


@app.get("/reports/{report_name}", tags=["Reports"])
async def get_report(request: Request, report_name: str):
    """
    Download the analysis report for a recent `POST /analyze` call.

    `report_name` is `<analysis_id>.html` (printable, self-contained) or
    `<analysis_id>.json` or `<analysis_id>.pdf`. Records expire after the retention period
    (STEGOSHIELD_RETENTION_SECONDS, default 3600) and, in local memory mode, on restart. Missing reports return 404.
    """
    # The name is matched against a strict allowlist before any lookup. It never reaches
    # the filesystem, and the download name is rebuilt from the validated ID.
    match = reports.REPORT_NAME_RE.match(report_name)
    if not match:
        raise HTTPException(status_code=400, detail=(
            "Malformed report name. Expected <analysis_id>.html , <analysis_id>.json or <analysis_id>.pdf."))
    analysis_id, fmt = match.groups()
    if request.app.state.backend is None:
        record = report_store.get(analysis_id, owner=request.state.user)
        cloud_store = request.app.state.cloud
        if record is None and cloud_store and cloud_store.vault:
            record = await _storage(cloud_store.vault.read, request.state.user, analysis_id)
    else:
        record = await _storage(request.app.state.backend.report, request.state.user, analysis_id)
    if record is None:
        raise HTTPException(status_code=404, detail=(
            "Report not found. It may have expired; analyse the image again."))
    return await run_in_threadpool(_report_response, record, fmt)


@app.post("/report", tags=["Reports"])
async def create_report(file: UploadFile = File(...),
                        format: str = Query("html", pattern="^(html|json|pdf)$")):
    """
    Analyse an upload and return its report directly as a download (`format=html|json|pdf`).

    Stateless: nothing is kept after the response, so no follow-up download link exists.
    Same validation and limits as POST /analyze.
    """
    record = await _run_analysis(file)
    return await run_in_threadpool(_report_response, record, format)


# Coordinates beyond any image the validator accepts (4096 px per side at most in practice).
MAX_TILE_COORD = 1 << 16


@app.post("/explain/tile", tags=["Explainability"])
async def explain_tile(file: UploadFile = File(...),
                       left: int = Form(..., ge=0, le=MAX_TILE_COORD),
                       top: int = Form(..., ge=0, le=MAX_TILE_COORD)):
    """
    Grad-CAM for one model-sized window of the uploaded image, at (left, top) in original
    pixels. Used by the dashboard when the user drags the tile box over the image.

    The window is moved inside the image if it overhangs an edge (the response gives the
    window actually used). Its score is the spatial model's uncalibrated P(stego) for that
    window only and does not change the analysis verdict. Same upload validation as
    POST /analyze. Nothing is stored: the image is re-sent with each request.
    """
    _check_declared_type(file)
    contents = await _read_upload(file)
    try:
        img = validate_image_bytes(contents)
    except ImageValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail)
    del contents
    try:
        result = await run_in_threadpool(_with_model_lock, detector.explain_window, img,
                                         left=left, top=top)
    except ExplainUnavailable as e:
        raise HTTPException(status_code=e.status_code, detail=reports.redact_paths(e.detail))
    except Exception:
        request_logger.exception("explain/tile: Grad-CAM failure")
        raise HTTPException(status_code=500, detail="Grad-CAM for this tile failed because of an internal error.")
    return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


@app.post("/localize", tags=["Explainability"])
async def localize_regions(file: UploadFile = File(...)):
    """
    **Experimental.** Suspicious-region map for the uploaded image: the spatial model's score
    for every tile it scores, plus one Grad-CAM heatmap covering the whole image, with tile
    boxes in original-image pixels.

    Optional and separate from classification: it forms no verdict and does not change any
    analysis. It shows which regions raised the model's score; it does not recover a hidden
    message or prove where data is embedded. Same upload validation as POST /analyze.
    Nothing is stored. Errors: 503 without a trained spatial checkpoint; 422 for an
    unsupported architecture or an image needing more tiles than the configured cap.
    """
    _check_declared_type(file)
    contents = await _read_upload(file)
    try:
        img = validate_image_bytes(contents)
    except ImageValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail)
    del contents
    try:
        result = await run_in_threadpool(_with_model_lock, detector.localize, img)
    except LocalizationUnavailable as e:
        raise HTTPException(status_code=e.status_code, detail=reports.redact_paths(e.detail))
    except Exception:
        request_logger.exception("localize: region map failure")
        raise HTTPException(status_code=500, detail="Region localization failed because of an internal error.")
    return JSONResponse(content=result, headers={"Cache-Control": "no-store"})


def _disarm(img):
    """Randomise the LSB plane and verify that nothing framed or text-like survives."""
    import numpy as np
    from app.classical.sequential_lsb import analyze_prefix_lsb_text
    from app.threat.disarm import disarm_lsb, psnr, to_png_bytes
    from app.threat.extract import extract_lsb_payload

    pixels = np.array(img.convert("RGB"), dtype=np.uint8)
    before = extract_lsb_payload(pixels)
    before_text = analyze_prefix_lsb_text(pixels)["evidence"]
    cleaned = disarm_lsb(pixels)
    after = extract_lsb_payload(cleaned)
    after_text = analyze_prefix_lsb_text(cleaned)["evidence"]
    if after["found"] or after_text >= 5.0:
        raise RuntimeError("disarm verification failed")
    png = to_png_bytes(cleaned)
    return png, {
        "X-StegoShield-Payload-Before": "framed-payload" if before["found"] else "none-recovered",
        "X-StegoShield-Text-Evidence-Before": f"{before_text:.2f}",
        "X-StegoShield-Text-Evidence-After": f"{after_text:.2f}",
        "X-StegoShield-PSNR-dB": f"{psnr(pixels, cleaned):.2f}",
        "X-StegoShield-Output-SHA256": hashlib.sha256(png).hexdigest(),
    }


@app.post("/disarm", tags=["Threat analysis"])
async def disarm_image(file: UploadFile = File(...)):
    """
    Return a disarmed copy of the uploaded image: the least significant bit of every colour
    sample is set to 0, which destroys any LSB-plane payload wherever it starts, changing
    each sample by at most one level (about 53 dB PSNR on the test images). The output is
    an RGB PNG without metadata or alpha. Before returning, the copy is checked: no framed
    payload and no text-like LSB stream may remain.

    Scope: removes LSB-plane payloads only; it does not repair or detect parser exploits.
    Same upload validation as POST /analyze. Nothing is stored.
    """
    _check_declared_type(file)
    contents = await _read_upload(file)
    try:
        img = validate_image_bytes(contents)
    except ImageValidationError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail)
    input_sha = hashlib.sha256(contents).hexdigest()
    del contents
    try:
        png, headers = await run_in_threadpool(_disarm, img)
    except Exception:
        request_logger.exception("disarm: failure")
        raise HTTPException(status_code=500, detail="Disarming the image failed because of an internal error.")
    headers.update({
        "X-StegoShield-Input-SHA256": input_sha,
        "Content-Disposition": f'attachment; filename="disarmed-{input_sha[:12]}.png"',
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    })
    return Response(png, media_type="image/png", headers=headers)


@app.get("/explain/{request_id}.png", tags=["Explainability"])
async def get_explainability_heatmap(request: Request, request_id: str):
    """
    Serve saved Grad-CAM explainability heatmap overlay PNG image.
    """
    # request_id is attacker-controlled and lands in a filesystem path. The default path
    # converter blocks a literal '/', but a percent-encoded one is decoded after routing,
    # so validate the decoded value against an allowlist before joining.
    if not REQUEST_ID_RE.match(request_id):
        raise HTTPException(status_code=400, detail="Malformed request ID.")

    if request.app.state.backend is not None:
        png = await _storage(request.app.state.backend.report, request.state.user, request_id, True)
        if not png:
            raise HTTPException(404, detail="Heatmap not found.")
        return Response(png, media_type="image/png")
    if report_store.get(request_id, owner=request.state.user) is None:
        raise HTTPException(status_code=404, detail="Heatmap not found.")
    file_path = os.path.join(EXPLAIN_DIR, f"{request_id}.png")
    # Past the retention period a heatmap is treated as gone even before the next prune.
    if (not os.path.isfile(file_path)
            or time.time() - os.path.getmtime(file_path) > reports.RETENTION_SECONDS):
        raise HTTPException(status_code=404, detail=f"Grad-CAM heatmap for request '{request_id}' not found.")

    return FileResponse(file_path, media_type="image/png")


async def scan_attachment(owner, raw, ext, mime):
    from io import BytesIO
    from starlette.datastructures import Headers
    upload = UploadFile(BytesIO(raw), filename="attachment."+ext, headers=Headers({"content-type":mime}))
    record = await _run_analysis(upload)
    result = await save_scan(app.state.cloud, owner, record, "gmail")
    if not result.get("history_saved"):
        raise HTTPException(503, "Gmail history unavailable")
    return result["verdict"]
