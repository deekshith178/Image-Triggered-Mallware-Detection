# AI-Powered Image-Triggered Malware Detection

**Project owner** [Deekshith (@deekshith178)](https://github.com/deekshith178)

[Dashboard review, architecture and Firebase setup](docs/review.md)

[Personal Gmail monitoring](docs/gmail.md) is optional and requires separate Google consent.

[Firebase signup, login and profiles](docs/firebase.md) use `firebase-review.bat`. The standard `review.bat` keeps cloud services disabled.

**First run** — [Create an account](docs/access.md) before opening the dashboard.
The API locks protected routes until credentials are configured.
See [PostgreSQL and Redis setup](docs/background.md) for queued scans and persistent history.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-1.0+-009688.svg)](https://fastapi.tiangolo.com/)

**Docs for running it:** [setup, tests and troubleshooting](#-quickstart-guide) · [reproducibility: versions, checkpoint hashes, dataset provenance, seeds](docs/reproducibility.md) · [Docker deployment, health/readiness, resources](docs/deployment_docker.md) · [configuration](.env.example)

The application detects hidden data in images and performs static triage of recovered payloads. Its verdicts describe evidence of steganography. The analysis is limited to the image and recovered content. It combines classical statistical steganalysis (Chi-Square, RS Analysis, and Sample Pair Analysis) with a spatial deep residual network (**SRNet**) and JPEG-domain analysis. Grad-CAM shows which regions influenced the spatial model.

Classical estimators are strong against naive LSB embedding but degrade sharply as the embedding rate falls or the embedding becomes content-adaptive; the deep branch exists to cover that gap. Whether it does so **on this dataset** is a measured question — see [`reports/final_report.md`](reports/final_report.md).

---

## 🌟 Key Features

- **Multi-Branch Architecture**:
  1. **Classical Branch**: Westfeld & Pfitzmann Chi-Square attack, Fridrich RS Analysis, and Dumitrescu Sample Pair Analysis (SPA). Operates on the luma plane — these estimators are defined over a single 1-D sample sequence.
  2. **Spatial Deep Learning Branch**: PyTorch implementation of **SRNet** (12-layer residual network with un-pooled front-end layers for noise-residual extraction). Takes **3-channel RGB**, because payloads here are embedded across all three LSB planes.
  3. **JPEG/DCT Branch**: $8 \times 8$ block Discrete Cosine Transform coefficient histogram analysis + PyTorch **JPEGNet**, on luma.
- **LSB-safe preprocessing**: spatial training uses **top-left crops**, and inference scores all tiles. Images smaller than the crop use nearest-neighbour expansion, which duplicates pixels. Every interpolation filter averages neighbouring pixels and erases the LSB plane the detectors read. Augmentation is limited to flips and 90° rotations for the same reason.
- **Grad-CAM Visual Explainability**: Gradient-weighted Class Activation Mapping overlays localising the detected anomaly, computed on `SRNet.layer11`.
- **Non-Leaking Dataset Splitter**: groups images by root cover ID so every stego derivative of a cover lands in the same split. Leakage is **measured** by intersecting the cover-ID sets of each split pair, not asserted.
- **FastAPI REST API Server**: `POST /analyse`, `GET /explain/{id}.png`, `GET /health`, matching the [`deployment.md`](deployment.md) §5 contract.
- **Honest evaluation engine**: every harness reports a majority-class baseline alongside its accuracy, returns `auc: None` rather than a placeholder when ROC-AUC is undefined, and refuses to score an untrained network.

---

## 🏗️ System Architecture

```mermaid
graph TD
    A[Input Image Upload] --> B[FastAPI REST API: POST /analyse]
    B --> C[Domain Router & Preprocessor]

    subgraph Detection Branches
        C -->|luma plane| D[Classical Statistical Branch: Chi-Square, RS Analysis, SPA]
        C -->|RGB, all tiles| E[Spatial DL Branch: SRNet 12-Layer ResNet]
        C -->|luma, JPEG only| F[JPEG/DCT Branch: 8x8 DCT Histogram + JPEGNet]
    end

    D --> G[Ensemble Fusion Layer]
    E --> G
    F --> G

    E --> H[Grad-CAM Explainability Engine]

    G --> I[JSON API Response]
    H --> I
```

---

## 📊 Benchmarks

Datasets and model weights are local artifacts. Check PROGRESS.md and run `python -m tools.release_check` to verify this checkout. See [evaluation results](reports/final_report.md) for historical measurements and limitations.

To produce them:

```bash
python reports/generate_final_report.py
```

Two things to know when reading the results:

- **The splits are class-imbalanced** — one clean cover per three stego derivatives — so a detector that answers "stego" every time scores the majority-class baseline. Every report table quotes that baseline next to the accuracy. Compare against the baseline, not against 50%.
- **The JPEG branch is architecturally complete but unevaluated.** The backing dataset is 100% PNG (spatial-domain LSB payloads), and JPEGNet detects quantised-DCT-coefficient embedding. There is nothing here for it to detect, so `app/jpeg_dl/train.py` and `eval.py` refuse PNG-only manifests instead of producing a checkpoint and metrics that would not describe JPEG steganalysis. The API correctly returns `applicable: false` for spatial-domain input.

---

## 🚀 Quickstart Guide

### 1. Installation

Python 3.13 is the verified version. Install the exact, audited versions from `requirements-lock.txt`. Install CPU torch first so Linux does not pull the multi-GB CUDA build:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements-lock.txt
```

(Use `.venv/bin/python` on Linux/macOS.) `requirements.txt` holds the loose version ranges. On its own it does **not** select the CPU build of torch.

No dataset, checkpoint or credentials are needed to install, test or run the API:

- Without `models/spatial_srnet.pt` the API runs statistical-only (`degraded: true`, `/ready` 503).
- The checkpoint is not in Git. Its SHA-256 and origin are in [`docs/reproducibility.md`](docs/reproducibility.md); copy the file into `models/`.
- The frontend is static files with no build step.

Training SRNet on CPU is impractical (~314 ms/image at 256px). For an NVIDIA GPU, replace torch after install:

```bash
python -m pip uninstall -y torch torchvision
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Confirm the GPU is visible before training:
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Pick the `cu###` index matching your driver — see https://pytorch.org/get-started/locally/.

### 2. Dataset & Non-Leaking Manifests

Build the manifest CSVs from the image dataset, measuring each stego image's true embedding rate against its own cover:

```bash
python data/build_manifests.py --compute-bpp
python -m data.verify_dataset
```

`verify_dataset` writes `data/processed/dataset_statistics.md` and **asserts** on measured cross-split cover overlap, so it fails loudly if a split ever leaks.

For a quick synthetic set with no real dataset present:

```bash
python data/generate_dummy.py
```

### 3. Run the Test Suite

```bash
.venv/Scripts/python -m pytest -q -p no:cacheprovider
```

The suite runs without the dataset, checkpoints, network access or secrets. Tests that need optional resources skip, and `-rs` (on by default in `pytest.ini`) prints each skip's reason. They carry markers so you can select or exclude them:

| Marker | Needs | Example |
|---|---|---|
| `requires_dataset` | `dataset/` or manifests built from it | `pytest -m "not requires_dataset"` |
| `requires_checkpoint` | `models/spatial_srnet.pt` | `pytest -m requires_checkpoint` |
| `requires_node` | Node.js on PATH (dashboard JS tests) | |

Other checks run by CI (`.github/workflows/ci.yml`):

```bash
.venv/Scripts/python tools/check_repo_hygiene.py              # no data, weights, .env or credentials committable
pip-audit -r requirements-lock.txt --no-deps --disable-pip    # known-vulnerability audit of the pins
docker compose config --quiet                                 # compose file validity
```

### 4. Train the Deep Model

```bash
python -m app.spatial_dl.train --batch_size 12 --crop_mode topleft  # SRNet, RGB, 256px
python -m app.spatial_dl.train --arch zhunet   # smaller/faster alternative
```

Training uses inverse-frequency class weights (so the model cannot score the baseline by always answering "stego"), keeps only the best checkpoint by validation accuracy, stops early on `--patience` epochs without improvement, and writes `models/spatial_srnet_history.json`. It prints the validation majority-class baseline every epoch and warns explicitly if the final model failed to beat it.

The JPEG branch will refuse to train on this dataset by design — see the note in [Benchmarks](#-benchmarks).

### 5. Evaluate

```bash
python -m app.classical.benchmark                                                    # classical estimators
python -m app.spatial_dl.eval                                                        # matched
python -m app.spatial_dl.eval --test_manifest data/processed/manifest_test_b64.csv   # mismatched
python -m app.spatial_dl.eval --test_manifest data/processed/manifest_test_zip.csv   # mismatched
python -m app.ensemble.eval_ensemble                                                 # full system
```

The `b64` and `zip` sets are the same held-out covers re-embedded with a payload encoding never seen in training. The gap between matched and mismatched performance is the honest measure of generalisation.

Both the classical and ensemble harnesses accept `--max_per_class N` for a faster partial run; any subsampling is printed and recorded in the output so a partial run can't be mistaken for a full one.

### 6. Launch the API Server

```bash
# First run only. Save the generated password in a password manager.
.venv/Scripts/python -m tools.manage_access add analyst
.venv/Scripts/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-proxy-headers
```

Dashboard at `http://127.0.0.1:8000/`, Swagger UI at `/docs`.

- Bind to `127.0.0.1` for local review. Scans and downloads require authentication. External traffic requires HTTPS.
- Configuration is through environment variables (`.env.example` lists them all: upload limit, CORS origins, checkpoint paths, readiness policy, retention, log directory). Keep credentials outside the repository.
- Use one worker: report records live in process memory.

Docker (CPU; weights mounted read-only, not baked in):

```bash
docker compose up --build -d
```

See [`docs/deployment_docker.md`](docs/deployment_docker.md) for resources and limitations.

### 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `pip` downloads several GB of `nvidia-*` packages | Install torch from the CPU index first (step 1). |
| `/health` says `degraded: true`, `/ready` is 503 `missing` | Copy `spatial_srnet.pt` into `models/`, then check its hash (`docs/reproducibility.md`). |
| `/ready` 503 `failed` | The checkpoint is corrupt or needs a non-allowlisted pickle global; see `logs/requests.log`. Set `STEGOSHIELD_ALLOW_UNSAFE_CHECKPOINTS=1` only for a file you trust. |
| `/ready` 503 `restart_required` | The checkpoint appeared after the first analysis; restart the server. |
| Dashboard tests skipped "Node.js not installed" | Install Node.js; it is only used by tests. |
| Tests skipped "archive (1) not present" / "manifest ... not built" | Expected without the dataset. Extract `dataset.zip` to `dataset/`, then `python data/build_manifests.py`. |
| Port 8765/8000 already in use | Start on another port (`--port 8766`). |
| Docker: `failed to connect to the docker API` | Start the Docker Desktop engine. |

---

## 🔌 API Endpoint Documentation

### `POST /analyse`

Analyses an uploaded image (`multipart/form-data`) with the multi-branch ensemble. `POST /analyze` is accepted as an alias.

The form field is named **`file`**:

```bash
curl -u analyst -X POST -F "file=@path/to/image.png" http://localhost:8000/analyse
```

```json
{
  "verdict": "STEGO_DETECTED",
  "confidence": 0.9999,
  "degraded": false,
  "branch_results": {
    "classical": {
      "method": "rs_analysis",
      "estimated_payload": 0.2764,
      "flagged": true,
      "consensus_verdict": "STEGO_DETECTED"
    },
    "spatial_dl": {
      "model": "SRNet",
      "score": 0.9998,
      "flagged": true,
      "weights_loaded": true,
      "tiles_scored": 4,
      "crop_mode": "tiled_256",
      "winning_tile": {"top": 0, "left": 0, "height": 256, "width": 256, "coordinate_space": "input"}
    },
    "jpeg_dl": {
      "applicable": false,
      "reason": "input is spatial domain (PNG/BMP), not JPEG"
    }
  },
  "fusion_weights": { "spatial_dl": 0.7, "classical": 0.3 },
  "explanation": {
    "gradcam_url": "/explain/req_1724574921.png",
    "gradcam_b64": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA..."
  },
  "latency_ms": 142,
  "disclaimer": "This system detects the statistical presence of hidden data. It does not analyze or confirm malicious payload execution."
}
```

A `warnings` array is added only when something needs flagging — it is absent on a clean, fully-trained run.

**`verdict` comes from the decision policy** ([`docs/decision_policy.md`](docs/decision_policy.md)). The `decision` block says which rule decided (`payload_override`, `score_band`, or `abstain`). The shipped policy sends all JPEGs to review (`UNCERTAIN`). The DCTR score is for display only. The decision also records the thresholds and where they came from, and, for UNCERTAIN, the reason codes: `borderline_score`, `detector_unavailable`, `non_finite_score`, `unsupported_input` (any JPEG, or smaller than the 256 px model window) and `policy_not_validated` (thresholds fitted for another checkpoint). `decision.legacy` is the pre-policy verdict. Thresholds are read from `models/decision_policy.json`, which `tools/evaluate_decision_policy.py` fits on validation data; without that file the built-in 0.55 / 0.35 band applies. `confidence` stays a heuristic score, not a probability.

**`degraded` matters.** If a branch has no trained checkpoint it is **excluded from fusion entirely**, not down-weighted: its output is noise, and noise at any non-zero weight still moves the verdict. The remaining weights renormalise so `confidence` stays a weighted mean on `[0,1]`, `degraded` becomes `true`, and a warning names the missing branch. An earlier version of this project served a randomly-initialised network's output as a detection score, which is why `weights_loaded` is surfaced on every branch.

### `GET /explain/{request_id}.png`

Serves the generated Grad-CAM overlay. Returns an error string rather than a heatmap when no trained checkpoint exists, since gradients from an untrained network are noise.

### `POST /localize` (experimental)

Optional suspicious-region map, separate from classification: it returns no verdict and changes no analysis. Same `file` field and upload checks as `/analyse`. The response gives each model tile's box (original-image pixels) and score, plus one transparent Grad-CAM heatmap covering the whole image. It shows which regions raised the spatial model's score. It does not recover a message or prove where data is embedded. In the dashboard: **04 Suspicious regions → Map suspicious regions**. Details, supported architectures, CPU cost and the measured comparison with ground-truth masks: [`docs/localization.md`](docs/localization.md).

```bash
curl -u analyst -X POST -F "file=@path/to/image.png" http://localhost:8000/localize
```

### `GET /health`

Liveness. Always 200 while the process is up. Returns:

- status, version, `degraded`;
- per-model checkpoint *presence* (the value `"loaded"` is kept for compatibility and means "file present");
- `limits.max_upload_bytes`;
- `decision_policy`: the policy name, thresholds and their source, and a `problem` if the policy file could not be used.

Missing spatial weights make health degraded; a missing JPEG model is listed separately.

### `GET /ready`

Readiness. Loads the spatial checkpoint with restricted unpickling and reports each model as `loaded`, `missing`, `failed` or `restart_required`. Returns 503 until the spatial model is loaded, unless `STEGOSHIELD_REQUIRE_SPATIAL_MODEL=false`.

---

## 🔒 Security, Ethics & Defensive Disclaimer

The application is developed for **defensive steganalysis** and digital media forensics.

- **Scope limitation**: it detects the statistical *presence* of embedded data. It does not decrypt, extract, exploit, or execute payload contents, and a positive verdict is not evidence of malicious intent.
- **False positives**: calibrate any deployment decision against the measured FPR on clean covers reported in `reports/final_report.md`, not against the accuracy headline.
- **Dual-use**: detection models can in principle inform anti-forensic embedding. This project builds on published benchmark methods (SRNet, Chi-Square, RS Analysis) rather than undisclosed ones, keeping the forensic capability transparent and auditable.

---

## 📜 License

**No licence has been chosen yet.** There is no `LICENSE` file; an earlier version of this README linked an MIT licence that was never added. Until the owner adds one, default copyright applies.

The dataset's origin and licence are unknown, and so are those of the trained checkpoint derived from it (see [`docs/reproducibility.md`](docs/reproducibility.md) §3).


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

