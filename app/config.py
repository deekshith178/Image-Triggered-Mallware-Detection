"""
Runtime configuration read from environment variables (see .env.example).

The service holds no secrets: there are no API keys, tokens or passwords to configure.
Every setting has a safe default, so `uvicorn app.main:app` works with no environment at
all. Invalid values fall back to the default rather than stopping the service; the value
actually in effect is reported by GET /health (`limits`) and GET /ready.
"""

from __future__ import annotations

import os

TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}


def env_int(name: str, default: int, minimum: int, maximum: int | None = None) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    value = max(minimum, value)
    return min(maximum, value) if maximum is not None else value


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in TRUE_VALUES:
        return True
    if raw in FALSE_VALUES:
        return False
    return default


def env_str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def parse_cors_origins(raw: str | None) -> list[str]:
    """
    Comma-separated origins, e.g. "http://localhost:3000,https://demo.example".

    Empty (the default) means no CORS headers at all: the dashboard is served by this same
    app, so browsers never need cross-origin access. "*" is honoured but never combined with
    credentials (the API uses no cookies or auth headers).
    """
    if not raw:
        return []
    origins = []
    for part in raw.split(","):
        origin = part.strip().rstrip("/")
        if origin and origin not in origins:
            origins.append(origin)
    return origins


# Upload limit in MiB. The dashboard's client-side pre-check stays at 20 MiB; the server
# value is authoritative and its 413 message states it.
MAX_UPLOAD_MB = env_int("STEGOSHIELD_MAX_UPLOAD_MB", 20, 1, 200)

CORS_ORIGINS = parse_cors_origins(os.environ.get("STEGOSHIELD_CORS_ORIGINS"))

# Checkpoint locations, relative to the project root unless absolute. In Docker the models
# directory is mounted read-only rather than baked into the image.
SPATIAL_MODEL_PATH = env_str("STEGOSHIELD_SPATIAL_MODEL", "models/spatial_srnet.pt")
JPEG_MODEL_PATH = env_str("STEGOSHIELD_JPEG_MODEL", "models/jpeg_dl.pt")
# Optional models trained with StegoShield_Colab_Models.ipynb. Report-only: shown in the
# response when the file exists, never fused and never part of the verdict.
ROBUST_SPATIAL_MODEL_PATH = env_str("STEGOSHIELD_ROBUST_SPATIAL_MODEL", "models/spatial_srnet_robust.pt")
LOCATOR_MODEL_PATH = env_str("STEGOSHIELD_LOCATOR_MODEL", "models/stego_locator.pt")
# Display-only DCTR JPEG detector trained on NINJA by tools/train_jpeg_dctr.py.
JPEG_DCTR_MODEL_PATH = env_str("STEGOSHIELD_JPEG_DCTR_MODEL", "models/jpeg_dctr.npz")
# EfficientNet JPEG detector trained on ALASKA2 by StegoShield_Colab_JPEG_CNN_alaska2.ipynb.
JPEG_CNN_MODEL_PATH = env_str("STEGOSHIELD_JPEG_CNN_MODEL", "models/jpeg_cnn.pt")

# GET /ready answers 503 until the spatial checkpoint has loaded. Set false to report a
# degraded (statistical-only) service as ready, e.g. for a demo without weights.
REQUIRE_SPATIAL_MODEL = env_bool("STEGOSHIELD_REQUIRE_SPATIAL_MODEL", True)

# Request log directory (relative to the project root unless absolute).
LOG_DIR = env_str("STEGOSHIELD_LOG_DIR", "logs")
