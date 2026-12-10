# StegoShield — Deployment Plan

**Scope:** deploy the classical + deep-learning steganography detection ensemble as a REST API, suitable for an academic demo, not production-scale mobile messaging infrastructure.

---

## 1. Deployment Philosophy

The original plan assumed hardware-attested (TEE/SGX) infrastructure, federated learning coordination across millions of devices, and >10,000 RPS throughput. None of that is appropriate or necessary for a student major project demo. This plan targets:

- **A single, reproducible, containerized service** that runs locally or on a free/low-cost cloud tier
- **A clear, honest demo path**: upload an image → get a verdict, confidence, and explanation
- **Documented limits** — this is a research/demo system, not a production security product

---

## 2. Deployment Tiers

### Tier 1 — Local Development Deployment (required, get this working first)
- Run via `docker compose up` on a laptop/lab machine
- FastAPI service + model weights loaded locally
- No external dependencies beyond the container
- Purpose: development, testing, viva demo fallback (works with no internet)

### Tier 2 — Cloud Demo Deployment (recommended, for live demo/access)
- Deploy the same container to a free/low-cost platform:
  - **Hugging Face Spaces** (Docker SDK) — simplest, free GPU/CPU tier, good for ML demos
  - **Render / Railway free tier** — simple Docker deploy, CPU only (fine for classical + lightweight CNN inference)
  - **Google Cloud Run** — pay-per-use, scales to zero, works well if you want a "real" cloud deployment on your resume
- Purpose: shareable public link for evaluators/panel to test without setup

### Tier 3 — (Optional, stretch) Batch/Throughput Demo
- If you want to demonstrate the API can handle multiple requests, use a simple load test (e.g., `locust` or `hey`) against Tier 1 or Tier 2 and report realistic numbers (e.g., "handles X requests/sec on a T4 GPU / 4-core CPU") — **measured, not claimed**

**Do not attempt:** Kubernetes clusters, multi-region deployment, TEE/SGX enclaves, or federated coordination across devices. These add complexity with no proportional benefit for a project of this scope and cannot be credibly demonstrated in a viva.

---

## 3. System Requirements

| Component | Requirement |
|---|---|
| Classical detector (chi-square/RS/SPA) | CPU only, negligible resources |
| Spatial DL detector (SRNet/Zhu-Net) | GPU recommended for training; CPU-only inference is feasible for demo (slower, but a single image takes seconds not minutes) |
| JPEG/DCT detector | Same as above |
| API service | 1-2 vCPU, 2-4 GB RAM sufficient for demo-scale traffic |
| Storage | Model weights (a few hundred MB total for both CNNs), no persistent database needed unless you add request logging |

---

## 4. Containerization Plan

### Dockerfile structure
```
stegoshield/
├── Dockerfile
├── requirements.txt
├── app/
│   ├── main.py              # FastAPI entrypoint
│   ├── classical/           # chi-square, RS, SPA
│   ├── spatial_dl/          # SRNet/Zhu-Net inference
│   ├── jpeg_dl/              # DCT-based detector
│   ├── ensemble/             # fusion logic
│   └── explain/              # Grad-CAM generation
├── models/                   # trained weights (spatial_dl.pt, jpeg_dl.pt)
└── docker-compose.yml
```

### Key steps
1. Base image: `python:3.11-slim` (CPU) — use a CUDA-enabled base image only if deploying with GPU access
2. Install PyTorch (CPU or CUDA build depending on target), SciPy, scikit-learn, FastAPI, Uvicorn, Pillow
3. Copy trained model weights into `models/` — **do not train inside the container**; train separately, bake in the final `.pt` files
4. Expose port 8000, run via `uvicorn app.main:app --host 0.0.0.0 --port 8000`
5. Keep image size down: don't include training scripts, raw datasets, or notebook checkpoints in the final image

---

## 5. API Contract (for deployment/testing reference)

```
POST /analyse
Content-Type: multipart/form-data
Body: image file

Response 200 OK:
{
  "verdict": "STEGO_DETECTED" | "CLEAN" | "UNCERTAIN",
  "confidence": 0.87,
  "branch_results": {
    "classical": {"method": "chi_square", "p_value": 0.02, "flagged": true},
    "spatial_dl": {"model": "SRNet", "score": 0.91, "flagged": true},
    "jpeg_dl": {"applicable": false, "reason": "input is PNG, not JPEG"}
  },
  "explanation": {
    "gradcam_url": "/explain/<request_id>.png"
  },
  "latency_ms": 340,
  "disclaimer": "This system detects the statistical presence of hidden data. It does not analyze or confirm malicious payload execution."
}
```

Keep the `disclaimer` field — it's a small thing that shows the evaluators you understand the actual scope of what steganalysis proves versus what "malware detection" implies.

---

## 6. Deployment Steps (Tier 1 → Tier 2)

### Step 1: Local build & test

```bash
docker build -t stegoshield:latest .
docker run --rm -p 8000:8000 stegoshield:latest
```

Pick reproducible smoke-test inputs from the held-out test split (writes
`data/samples/clean.png`, `data/samples/stego.png` and a `provenance.json` recording which
source image and payload family each came from):

```bash
python data/make_samples.py
```

Then, from another shell:

```bash
# Health — also reports whether trained checkpoints are present
curl http://localhost:8000/health

# Analyse. NOTE: the multipart field is named "file", not "image".
curl -X POST -F "file=@data/samples/clean.png" http://localhost:8000/analyse
curl -X POST -F "file=@data/samples/stego.png" http://localhost:8000/analyse
```

**Bake the weights in before building.** `models/` is copied into the image by the
Dockerfile, so train first (`python -m app.spatial_dl.train`) and rebuild. If `models/` is
empty, the container still starts and answers requests, but `/health` reports
`"degraded": true` and every `/analyse` response carries `degraded: true` plus a warning —
the deep branch is excluded from fusion rather than contributing an untrained network's
noise. That is the intended failure mode, not a working deployment.

### Step 2: Push to a container registry

```bash
docker tag stegoshield:latest <registry>/stegoshield:latest
docker push <registry>/stegoshield:latest
```

(Docker Hub free tier or GitHub Container Registry both work fine)

### Step 3: Deploy to chosen platform

These are ready to run once you have an account on the platform. Substitute the
`<placeholders>`; nothing else needs editing.

**Hugging Face Spaces (Docker SDK)** — simplest, free CPU tier:

```bash
pip install huggingface_hub
huggingface-cli login                      # paste a WRITE token from hf.co/settings/tokens

huggingface-cli repo create stegoshield --type space --space_sdk docker
git remote add space https://huggingface.co/spaces/<your-username>/stegoshield
git push space main
# Space builds from the repo Dockerfile automatically.
# Public URL: https://<your-username>-stegoshield.hf.space
```

Spaces expects the app on port 7860 by default. Either add `app_port: 8000` to the
`README.md` YAML front-matter of the Space, or change the Dockerfile `CMD` port to 7860.

**Render** — connect the GitHub repo in the dashboard, choose *Docker*, or use their CLI:

```bash
# Dashboard: New > Web Service > Build from Dockerfile > Instance: Free
#            Health Check Path: /health
# Render reads $PORT, so set the start command to:
uvicorn app.main:app --host 0.0.0.0 --port $PORT
```

**Google Cloud Run** — pay-per-use, scales to zero:

```bash
gcloud auth login
gcloud config set project <your-project-id>
gcloud services enable run.googleapis.com artifactregistry.googleapis.com

gcloud builds submit --tag gcr.io/<your-project-id>/stegoshield:latest

gcloud run deploy stegoshield \
  --image gcr.io/<your-project-id>/stegoshield:latest \
  --port 8000 \
  --memory 4Gi \
  --cpu 2 \
  --timeout 120 \
  --allow-unauthenticated \
  --region <your-region>
```

`--memory 4Gi` is deliberate: PyTorch plus SRNet weights exceeds the 512 MiB default and the
container will be OOM-killed on the first request at the default setting.

### Step 4: Smoke test the public endpoint

```bash
BASE=https://<your-public-url>
curl $BASE/health
curl -X POST -F "file=@data/samples/clean.png" $BASE/analyse
curl -X POST -F "file=@data/samples/stego.png" $BASE/analyse
```

Compare the `verdict` and `confidence` against the local Tier-1 run on the same two files.
They should match; a difference means the deployed image has different weights (or none).

### Step 5: Document access for evaluators

- Public URL + the example curl above
- `app/static/index.html` is served at `/` and gives non-technical evaluators an upload
  button, so no curl is needed

---

## 7. Monitoring & Logging (lightweight, appropriate for scope)

- Basic request logging (timestamp, verdict, latency) to a local file or simple SQLite — **not** Prometheus/Grafana/OpenTelemetry, that's disproportionate infrastructure for a demo API
- If you want a metrics story for the report, log enough to produce: average latency, verdict distribution over your test run, per-branch agreement rate

---

## 8. Security & Privacy Notes (honest version)

- This is a demo/research system — **do not** claim production-grade security guarantees (no TEE, no formal threat model against a malicious API operator)
- If handling any user-uploaded images beyond your own test set, state clearly: images are processed transiently for inference and not stored beyond the request (and actually implement it that way — don't persist uploaded images to disk beyond temp processing)
- No real personal/messaging data should be used at any point — stick to BOSSbase/BOWS2/ALASKA2 and your own synthetic test images

---

## 9. Deployment Checklist

Each item names the evidence that satisfies it. An item is ticked only when that evidence
exists in the repo — not when the code that would produce it has been written.

### Tier 1 — local (in scope)

| # | Item | Status | Evidence |
|---|---|---|---|
| 1 | Dockerfile builds cleanly and runs locally | ☐ | Not run here (Docker engine not running, deferred by the user). `docker compose config` passes. The CI `docker` job builds the image and checks `/health` 200, `/ready` 503 and `/analyze` without weights. See docs/deployment_docker.md (2026-10-16) |
| 2 | `/analyse` returns correct schema on both cover and stego test images | ☐ | curl output for `data/samples/clean.png` and `stego.png`, inputs traceable via `data/samples/provenance.json` |
| 3 | Model weights supplied to the container, not trained at runtime | ◐ | **Changed 2026-10-16:** weights are mounted read-only (`./models:/app/models:ro`), not baked in, so the image holds no data or weights. `CMD` runs uvicorn only. `/ready` reports whether the checkpoint loaded. Pending an actual container run |
| 4 | Response includes branch-level breakdown, not just final verdict | ☑ | `branch_results` with `classical` / `spatial_dl` / `jpeg_dl` sub-objects, plus `fusion_weights` showing each branch's contribution — `app/ensemble/fusion.py` |
| 5 | Disclaimer field present and accurate | ☑ | `DISCLAIMER` constant, emitted on every response — `app/ensemble/fusion.py` |
| 6 | Basic logging in place | ☑ | `log_requests` middleware → `logs/requests.log` (timestamp, method, path, status, latency) — `app/main.py` |
| 7 | README with setup + example request for anyone reproducing locally | ☑ | `README.md` — install (CPU **and** GPU), manifest build, train, evaluate, run, plus a `curl` example naming the `file` form field |
| 8 | No hardcoded secrets/API keys in the repo | ☑ | The service reads no credentials at all; a repo-wide grep for key/secret/token/password assignments returns nothing |

☑ satisfied · ◐ partially satisfied · ☐ pending an actual run

### Tier 2 — public deployment (out of scope for this pass)

| # | Item | Status | Note |
|---|---|---|---|
| 9 | Public deployment is live and reachable | ☐ | Deferred by decision — needs a Hugging Face / Render / GCP account. Ready-to-run commands for all three are in §6 Step 3; nothing else needs editing beyond the `<placeholders>` |

### Two things worth checking before a public deploy

- **`/explain/{id}.png` writes to disk.** Since 2026-10-16, Grad-CAM overlays older than the
  retention period (1 h) are pruned after each analysis.
- **CORS** is off by default since 2026-10-16. It was `allow_origins=["*"]` with credentials.
  To allow specific origins, set `STEGOSHIELD_CORS_ORIGINS`; credentials are never allowed.
- **No authentication or rate limiting.** Put a reverse proxy in front before any public
  exposure. Current Docker notes, resources and limits: `docs/deployment_docker.md`.

---

## 10. What Changed From the Original Deployment Vision (for your report's "design decisions" section)

| Original (AI-Shield) | Rescoped (StegoShield) | Why |
|---|---|---|
| TEE/SGX hardware-attested gateway | Standard containerized REST API | TEE deployment is a systems project on its own; not implementable/verifiable in this timeframe |
| Federated split-inference across devices | Single centralized inference service | No real device fleet to federate across; federated learning needs multi-week infra + multiple participants to mean anything |
| >10,000 RPS target | Realistic, measured throughput on demo hardware | Report actual load-test numbers instead of an unverified target |
| Android/iOS SDK + WhatsApp hook | REST API only, testable via curl/simple web page | No access to messaging platform internals; API-first is the honest integration point |
| SHAP + Grad-CAM + Prometheus + Grafana + OpenTelemetry dashboard | Grad-CAM + simple request logging | Proportional observability for a demo system, not enterprise monitoring stack |

### Spatial tile and explanation contract

The spatial score is the maximum over all 256px tiles (four for a 512x512 upload).
`branch_results.spatial_dl` includes `tiles_scored`, `crop_mode`, and `winning_tile`.
Grad-CAM explains that winning tile; `explanation.tile` gives its top/left/height/width,
or null when no overlay is available. Bounds use input pixels unless `coordinate_space`
is `nearest_expanded`, which explicitly identifies the small-image nearest-neighbour
expansion. The overlay is a tile image, not a full-upload overlay.
More tiles provide more opportunities for false positives. Select thresholds using
validation data and report held-out FPR alongside TPR; softmax scores are not evidence
of calibrated probability. JPEG centre cropping retains its training convention and
has not been validated on the current PNG-only dataset.

Historical training measurements (2026-08-28): RTX 3050 Laptop 4 GB, PyTorch
2.11.0+cu128, batch 12. Batch 16 caused a measured throughput cliff. These are not
claims about the current machine; check CUDA availability before training.
