# Running StegoShield in Docker

Use this procedure for a private candidate. The December 11, 2026 smoke results cover an older build. Repeat the checks for the current image before release.

## Why Docker fits

One FastAPI process serves the API and the static dashboard. Default memory mode needs an account registry and model files. See [background processing](background.md) for the optional queued configuration.

- No GPU is assumed. The image installs CPU wheels of torch.
- Weights are mounted, not baked in. The image holds no data, no weights and no secrets.
- The process runs as an unprivileged user (uid 10001). It only writes to `/app/logs` and `/app/app/explain/output`.

## Run

```bash
cp -n .env.example .env           # preserve any existing configuration
# Configure STEGOSHIELD_KEY_HASHES privately before starting the service.
docker compose up --build -d
curl http://127.0.0.1:8000/health # liveness
curl http://127.0.0.1:8000/ready  # model readiness
```

For authenticated traffic configure STEGOSHIELD_KEY_HASHES in the container environment
and terminate TLS at a trusted proxy. Docker bridge requests can appear as non-loopback
even on a local machine. Use [native local startup](access.md) for direct HTTP access on loopback.

- Compose publishes the port on **127.0.0.1 only**, to limit exposure of the backend.
- `./models` is mounted read-only at `/app/models`.
- Without `models/spatial_srnet.pt` the service still runs in degraded, statistical-only mode, and `/ready` returns 503.

Plain Docker:

```bash
docker build -t stegoshield:dev .
docker run --rm -p 127.0.0.1:8000:8000 -v "$PWD/models:/app/models:ro" stegoshield:dev
```

## Health and readiness

### Release evidence and rollback

1. Use a clean checkout and an isolated environment containing the exact locked dependencies. Run the native server on loopback using [account setup](access.md). Run `python -m tools.release_check` from the same environment. It writes `reports/local-release-check.json` and exits with a nonzero status for any failed check. Review the file locally because it contains repository paths and installed versions.
2. Confirm the commit, policy and model hashes against the reviewed candidate. The preflight compares local spatial and DCTR files to repository metadata. Other checksums identify files for review. The HTTP probes do not prove which files a running process loaded. Restart after changing weights.
3. Require passing Linux tests, dependency audit and container smoke checks for the same commit. Record the image ID using `docker image inspect --format '{{.Id}}' stegoshield:dev`. Record the immutable registry digest if publishing later. Archive the test XML, audit results, benchmark, model evaluation and preflight separately from the image. Keep private files and secrets out of build artifacts.
4. Retain the previous image by immutable ID and keep its matching model directory, policy and configuration available. Stage the candidate on a separate loopback port. Verify sign-in, anonymous denial, a known benign PNG, a JPEG review result and both report downloads. Confirm retention and account isolation. Verify proxy trust, TLS, limits and monitoring before routing any external traffic.
5. Stop rollout if readiness fails, report access crosses accounts, known images regress, or errors or latency exceed the agreed budget. Route traffic back to the previous healthy instance and drain the candidate. If a restart is necessary, restore the previous immutable image and matching read-only model mount together. Recheck readiness and the same smoke cases. In-memory reports expire on shutdown. For queued mode, drain workers first and verify schema compatibility before any version change.

Passing the local preflight does not establish detector accuracy, licensing, or production approval.

| Endpoint | Meaning | Status codes |
|---|---|---|
| `GET /health` | Liveness: the process answers. Also reports checkpoint *presence*, `degraded` and `limits.max_upload_bytes`. | Always 200 while up |
| `GET /ready` | Readiness: loads the spatial checkpoint (restricted unpickling) and reports each model as `loaded`, `missing`, `failed` or `restart_required`. | 200 when ready, 503 otherwise |

Details:

- `/ready` never includes server paths. Load errors go to `logs/requests.log`.
- Set `STEGOSHIELD_REQUIRE_SPATIAL_MODEL=false` to call a statistical-only service ready.
- JPEG detectors are optional and report-only. JPEG files require review.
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
- **Authentication and per-process quotas are required.** Keep the backend private and enforce TLS and edge limits before network deployment. CORS is off unless `STEGOSHIELD_CORS_ORIGINS` is set.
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
