# Running StegoShield in Docker

Recorded 2026-10-16. **The image has not yet been built or run on this machine**: Docker Desktop is installed (CLI 29.7.2), but its engine was not running, and starting it was deferred by the user. `docker compose config` was validated locally. The CI `docker` job (`.github/workflows/ci.yml`) builds the image and smoke-tests it on every push. Until that job has run, treat the image as unverified.

## Why Docker fits

One FastAPI process serves the API and the static dashboard. There is no JS build, database or queue. The only external inputs are checkpoint files. So a single CPU container is enough:

- No GPU is assumed. The image installs CPU wheels of torch.
- Weights are mounted, not baked in. The image holds no data, no weights and no secrets.
- The process runs as an unprivileged user (uid 10001). It only writes to `/app/logs` and `/app/app/explain/output`.

## Run

```bash
cp .env.example .env              # optional; every value has a safe default
docker compose up --build -d
curl http://127.0.0.1:8000/health # liveness
curl http://127.0.0.1:8000/ready  # model readiness
```

Then open http://127.0.0.1:8000/ for the dashboard.

- Compose publishes the port on **127.0.0.1 only**, because the API has no authentication.
- `./models` is mounted read-only at `/app/models`.
- Without `models/spatial_srnet.pt` the service still runs in degraded, statistical-only mode, and `/ready` returns 503.

Plain Docker:

```bash
docker build -t stegoshield:dev .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/models:/app/models:ro" stegoshield:dev
```

## Health and readiness

| Endpoint | Meaning | Status codes |
|---|---|---|
| `GET /health` | Liveness: the process answers. Also reports checkpoint *presence*, `degraded` and `limits.max_upload_bytes`. | Always 200 while up |
| `GET /ready` | Readiness: loads the spatial checkpoint (restricted unpickling) and reports each model as `loaded`, `missing`, `failed` or `restart_required`. | 200 when ready, 503 otherwise |

Details:

- `/ready` never includes server paths. Load errors go to `logs/requests.log`.
- Set `STEGOSHIELD_REQUIRE_SPATIAL_MODEL=false` to call a statistical-only service ready.
- The JPEG model is reported but never required, because no JPEG checkpoint exists.
- The image `HEALTHCHECK` uses `/health`. Point orchestrator readiness probes at `/ready`.
- Analyses run in a worker thread behind one model lock, so `/health` and `/ready` keep answering during a long analysis. This is covered by `tests/test_deployment_security.py::test_liveness_answers_while_an_analysis_is_running`.

## Resource requirements (measured on the host, not in a container)

Host: Intel Core i5-12450H, 7.7 GB RAM, Windows 11, Python 3.13.1, torch 2.14.0 CPU, 8 torch threads, run2 checkpoint, in-process TestClient.

| Step | Time | Process memory |
|---|---:|---:|
| Import app + torch | 6.0 s | 325 MB |
| `/ready` (load spatial checkpoint) | 0.1 s | 352 MB |
| Analyse 512×512 PNG (4 tiles, 0.8 MB) | 0.9 s | peak 587 MB |
| Analyse 2048×2048 PNG (64 tiles, 12 MB) | 8.0 s | peak 689 MB |
| Analyse 4096×4096 PNG (256 tiles, 48 MB; limit raised to 60 MB for this test) | 31.0 s | peak 1,182 MB |

Recommendations:

- At least 2 CPU cores and 2 GB RAM.
- Compose sets limits of 4 CPUs and 3 GB.
- Image size is dominated by CPU torch. Expect roughly 1.5–2 GB (estimate; not measured, since the image was not built here).
- Tune threads with `OMP_NUM_THREADS` / `torch` defaults if the container is CPU-limited.

## Limitations

- **Single worker.** Report records live in process memory: they are lost on restart and not shared between workers or replicas. Keep `--workers 1`, or add a shared store first.
- **Serialised analyses.** One analysis or Grad-CAM pass runs at a time; requests queue in the threadpool (40 threads by default). A 4096² image holds the lock for about 30 s.
- **No authentication or rate limiting.** Do not expose the port publicly without a reverse proxy that adds both. CORS is off unless `STEGOSHIELD_CORS_ORIGINS` is set.
- **No log rotation.** `logs/requests.log` grows without bound. Inside the container it is not on a volume, so it is lost when the container is removed.
- **Upload limit.**
  - `STEGOSHIELD_MAX_UPLOAD_MB` (default 20, range 1–200) applies to every upload endpoint.
  - It is enforced from `Content-Length` and while streaming, so chunked bodies are capped too.
  - The dashboard's client-side pre-check is fixed at 20 MB. Raising the server limit above 20 only helps API clients.
- **Not validated:**
  - JPEG detection is unvalidated.
  - The spatial model does not beat the majority baseline on validation accuracy. See `docs/reproducibility.md`.
  - The detector finds statistical traces. It is not proof.
- **GPU.** Not supported in the image. For GPU inference use a CUDA base image and the matching torch index; this has not been tried.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine` | Docker Desktop's engine is not running. Start Docker Desktop and wait for "Engine running". |
| `/ready` 503 with `"state": "missing"` | No `models/spatial_srnet.pt` on the host, or it is not mounted at `/app/models`. |
| `/ready` 503 with `"state": "failed"` | The checkpoint is corrupt, or it needs a non-allowlisted pickle global. Check the hash (`docs/reproducibility.md`) and `logs/requests.log`. |
| `/ready` 503 with `"state": "restart_required"` | The checkpoint was added after the first analysis. Restart the container. |
| `413` on upload | The file exceeds `STEGOSHIELD_MAX_UPLOAD_MB`. |
| `PermissionError` writing logs | A bind-mounted `logs/` must be writable by uid 10001. |
| Very slow analyses | Large images are tiled into 256 px windows. Cost scales with area (see the table above). |
