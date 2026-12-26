# StegoShield API + dashboard, CPU-only (docs/deployment_docker.md).
#
# Model weights are NOT copied into the image: mount them at /app/models (docker-compose.yml
# does this read-only). Without a checkpoint the API still starts, /health is 200 and
# /ready is 503 (statistical-only, degraded analysis).
FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# libgl1/libglib2.0-0: runtime libraries for opencv-python (used by data/tools scripts).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# CPU wheels first, so the locked torch pin does not pull CUDA builds (several GB).
ARG TORCH_VERSION=2.14.0
ARG TORCHVISION_VERSION=0.29.0
RUN pip install torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements-lock.txt ./
RUN pip install -r requirements-lock.txt && pip check
COPY requirements-firebase.txt ./
ARG WITH_FIREBASE=0
RUN if [ "$WITH_FIREBASE" = "1" ]; then pip install -c requirements-lock.txt -r requirements-firebase.txt && pip check; else test "$WITH_FIREBASE" = "0"; fi

# Unprivileged runtime user; it owns only the directories the app writes to.
RUN useradd --create-home --uid 10001 stegoshield \
    && mkdir -p /app/logs /app/app/explain/output /app/models \
    && chown -R stegoshield:stegoshield /app/logs /app/app/explain/output

COPY app/ ./app/
RUN test -f app/main.py && test -f app/jobs.sql && test -f app/static/index.html && test -f app/static/dashboard.js \
    && test -f app/static/icons/icon-192.png \
    && chown -R stegoshield:stegoshield /app/app/explain/output

USER stegoshield
EXPOSE 8000

# Liveness only. Model readiness is GET /ready (503 until the spatial checkpoint loads).
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# One worker: analysis records for report downloads live in process memory.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
