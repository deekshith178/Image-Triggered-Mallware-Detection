# StegoShield: Technology Reference

A plain-language catalogue of every library, framework and tool the project uses:
what it is, why it is here, how it is used, and what else could have been picked.
Use this to prepare the presentation. Every entry says what to point at in the
project when a question comes up.

---

## 1. Programming language and runtime

### Python 3.13 (CPython)
- **What it is:** the main programming language. Everything on the server, the models and the tools is Python.
- **Why:** the deep-learning, image and web libraries we needed (PyTorch, scikit-learn, Pillow, FastAPI) all live in Python. 3.13 is current and supported everywhere we deploy.
- **How we use it:** `.venv/Scripts/python` is the pinned interpreter; `requirements-lock.txt` records the exact package versions it was tested with.
- **Alternatives:** C++ (fast but slow to build in), JavaScript/TypeScript (great front-end, no serious ML stack), Java (no modern ML stack).
- **Advantage:** readable, enormous library choice for ML and web, fast enough because the heavy parts run in C under PyTorch and NumPy.

### Node.js (indirect)
- Needed only to run small JavaScript test fixtures and the Word-report builder. The product does not need Node at runtime.

---

## 2. Deep learning and numerical computing

### PyTorch 2.14 (`torch`) and TorchVision 0.29 (`torchvision`)
- **What they are:** PyTorch is the deep-learning framework; TorchVision adds image models (we use EfficientNet-B0) and image utilities.
- **Why:** the two models we train — **SRNet** (12-layer residual network for pixel-level steganalysis) and the **JPEG CNN** (EfficientNet-B0) — are PyTorch models. The checkpoint format and the Grad-CAM explainer are built around PyTorch's autograd.
- **How we use it:**
  - `app/spatial_dl/model.py`: SRNet in PyTorch.
  - `app/jpeg_dl/cnn_detector.py`: EfficientNet-B0 from TorchVision.
  - `app/spatial_dl/predict.py` and `app/jpeg_dl/predict.py`: inference, loaded with a **restricted unpickler** in `app/checkpoints.py` so a hostile checkpoint cannot run arbitrary code.
  - CPU-only wheels in production (`.venv-gpu` is a separate environment for GPU work).
- **Alternatives:** TensorFlow/Keras (older research in steganalysis, less flexible for custom loss and layers), JAX (fast but a smaller image ecosystem).
- **Advantage:** reads like plain Python, debugs easily, has first-class support for ONNX if we ever need to export, and the research papers in steganalysis publish PyTorch code.

### NumPy 2.5
- **What it is:** array maths. Everything numerical, from DCT features to score fusion, uses it.
- **Why:** every other scientific library in Python speaks NumPy arrays.
- **How we use it:** `app/classical/*.py`, `app/jpeg_dl/dctr.py`, `app/ensemble/fusion.py` — every detector produces NumPy arrays.
- **Alternative:** pure Python lists (hundreds of times slower).
- **Advantage:** C-speed, broadcasting, zero-copy sharing with PyTorch and OpenCV.

### SciPy 1.18
- **What it is:** scientific algorithms built on NumPy (statistics, signal processing, special functions).
- **Why:** the classical chi-square test uses SciPy's statistics, and image resampling / FFT routines appear in the robustness checks.
- **How we use it:** `app/classical/chi_square.py`, `app/ensemble/resampling.py`, confidence-interval helpers in evaluation.
- **Alternative:** reimplementing by hand (easy to get wrong).
- **Advantage:** peer-reviewed algorithms we don't have to maintain.

### scikit-learn 1.9
- **What it is:** classic machine learning (classifiers, calibration, metrics, splits).
- **Why:** the DCTR JPEG detector is a **linear SVM** (`sklearn.svm.LinearSVC`) on top of DCTR features. We also use `sklearn.metrics` for ROC/AUC, confusion tables and the calibration curves, and `sklearn.calibration` / isotonic regression for probability calibration (`app/evaluation/calibration.py`).
- **How we use it:** `tools/train_jpeg_dctr.py`, `app/jpeg_dl/dctr_detector.py` (loads the trained SVM), `app/evaluation/*.py`.
- **Alternative:** writing the SVM/calibration code ourselves.
- **Advantage:** well-tested, documented, and the same API across many models makes experiments easy.

### Pandas 3.0
- **What it is:** tabular data (DataFrame).
- **Why:** manifests, evaluation results and per-image CSVs are read and written as tables.
- **How we use it:** `evaluate.py`, `app/evaluation/dataset.py`, `tools/evaluate_*.py`.
- **Alternative:** the standard library's `csv` module (works for one file, awkward for joins and group-by).
- **Advantage:** group-by, joins, missing-value handling and fast CSV I/O.

---

## 3. Image handling

### Pillow (PIL) 12
- **What it is:** read, write and convert image formats.
- **Why:** StegoShield accepts PNG, BMP, JPEG, PGM and PPM. Pillow is the standard decoder in Python.
- **How we use it:** `app/image_validation.py` (size, format and pixel-count checks), every detector that reads an uploaded image.
- **Alternative:** OpenCV's decoder (BGR by default, no RGBA transparency handling), ImageMagick (external process).
- **Advantage:** pure Python API, exact byte-for-byte decoding, maintained for decades.

### OpenCV (`opencv-python`) 5
- **What it is:** C++ computer-vision library with Python bindings.
- **Why:** fast resampling, drawing on heatmaps, and some robustness transforms.
- **How we use it:** `app/robustness/transforms.py`, locator image utilities in `tools/evaluate_localization.py`.
- **Alternative:** scikit-image (slower, pure Python).
- **Advantage:** C-speed for pixel-heavy work.

### matplotlib 3.11
- **What it is:** plotting.
- **Why:** the Grad-CAM heatmap, the evaluation PDF charts and the robustness plots.
- **How we use it:** `app/explain/gradcam.py`, `reports/generate_final_report.py`, the Colab notebooks.
- **Alternative:** Plotly (interactive, heavier), Pillow drawing (no axes or colour maps).
- **Advantage:** mature, works headless on a server, every reviewer knows how to read it.

---

## 4. Web service

### FastAPI 0.141
- **What it is:** modern Python web framework for building REST APIs.
- **Why:** the dashboard and the automation talk to the model through a REST interface. FastAPI auto-generates the Swagger page at `/docs`, validates every request against type hints, and runs async requests off one event loop.
- **How we use it:** `app/main.py` defines every endpoint — `/analyze`, `/disarm`, `/localize`, `/explain/tile`, `/reports/{id}.html|json`, `/health`, `/ready`.
- **Alternatives:** Flask (older, no async, no built-in validation), Django (too big for a small API), Node/Express (would need a second language).
- **Advantage:** type safety, OpenAPI schema for free, async-ready and the fastest Python framework in benchmarks.

### Uvicorn 0.53 (ASGI server)
- **What it is:** the server that actually listens on the TCP port and talks HTTP for FastAPI.
- **Why:** FastAPI by itself does not open a socket; Uvicorn is the recommended runner.
- **How we use it:** `python -m uvicorn app.main:app --host 127.0.0.1 --port 8765` (also in `.claude/launch.json` and the Docker image).
- **Alternative:** Hypercorn (equivalent), Gunicorn (prefork, no async).
- **Advantage:** written in Rust/C extensions (`uvloop`, `httptools`), small, fast, trivially restartable.

### Starlette 1.6
- **What it is:** the lower-level web toolkit that FastAPI is built on.
- **How we use it:** indirectly, through FastAPI, plus a few middleware classes for security headers in `app/main.py`.

### Pydantic 2.13
- **What it is:** data validation and modelling with type hints.
- **Why:** every request and response in FastAPI goes through a Pydantic model that checks types and ranges.
- **How we use it:** inside FastAPI; also in `app/ensemble/decision_policy.py`, which defines the policy JSON format.
- **Alternative:** Marshmallow (older, slower), dataclasses + manual checks.
- **Advantage:** fast (its core is Rust) and type-safe.

### python-multipart 0.0.32
- **What it is:** parses `multipart/form-data` (file uploads).
- **Why:** `/analyze` and `/disarm` accept uploaded images.

### httpx 0.28
- **What it is:** modern HTTP client (sync and async).
- **Why:** every test calls the API with `httpx.AsyncClient`, and the email scanner uses `httpx.Client` to post images to `/analyze`.
- **How we use it:** `tests/*.py` and `tools/email_scanner.py`.
- **Alternative:** `requests` (sync only, no HTTP/2), `aiohttp` (async only, less friendly API).
- **Advantage:** one library for both sync and async, same API.

### Jinja2 3.1
- **What it is:** HTML template engine (used by FastAPI's Swagger and by some report helpers).
- **Why:** it comes along with FastAPI; we also use it in a couple of report builders.

---

## 5. Front end (dashboard)

The front end is **vanilla HTML, CSS and JavaScript — no framework and no build step**.

### Why no framework?
- The dashboard is one page; React or Vue would add megabytes of JavaScript and a build pipeline for no gain.
- No framework means no `npm install`, no bundler, no version mismatches. The whole UI is three files under `app/static/` and ships inside the FastAPI image.

### What we did use
- **`index.html`** — the markup.
- **`dashboard.css`** — one hand-written stylesheet, uses modern CSS variables for the light/dark theme and container queries for responsive panels (CSS feature, not a library).
- **`analysis-view.js`** — a small module of pure helpers (verdict wording, meter maths) with its own tests under Node.
- **`dashboard.js`** — the browser code that fetches `/analyze`, draws the result and runs the Grad-CAM tile.
- **`sw.js`** — a Service Worker, so the dashboard installs as a Progressive Web App (PWA) on phones and desktops. It caches the UI shell and lets Android share an image into the app.
- **`manifest.webmanifest`** — the PWA manifest.
- **System font** (Inter if installed, else the system sans-serif), no web-font download.

**Advantage:** the whole UI loads in one HTTP round trip, works offline for the shell, and installs as a mobile app.

---

## 6. Models and detectors (what the project itself provides)

### SRNet (spatial deep model)
- **What:** a 12-layer residual network, inspired by Boroumand et al. 2019, that scans RGB tiles for LSB-plane differences.
- **Why:** classical statistical tests fail on small or adaptive payloads; the deep model fills that gap.
- **How:** `app/spatial_dl/model.py` defines it; `app/spatial_dl/predict.py` tiles the image and takes the highest tile score.
- **Advantage over a plain CNN:** residual blocks preserve the small LSB signal that pooling layers destroy. We also skip near-uniform tiles so a black border doesn't fool it.

### JPEG CNN (EfficientNet-B0)
- **What:** TorchVision's EfficientNet-B0 trained on the ALASKA2 competition data.
- **Why:** JPEG stego lives in the DCT coefficients, not the pixels; this network learns that domain.
- **How:** `app/jpeg_dl/cnn_detector.py`.
- **Advantage over a bigger model:** EfficientNet-B0 is small (5 million parameters), fits in CPU memory, trains in Colab's time limits.

### DCTR + Linear SVM (JPEG)
- **What:** the classic DCTR feature set with a linear SVM classifier.
- **Why:** small, fast, no GPU needed, and a sanity-check for the CNN.
- **How:** `app/jpeg_dl/dctr.py` (features), `app/jpeg_dl/dctr_detector.py` (classifier).
- **Advantage over a deep model:** interpretable, trains on CPU in minutes.

### Classical statistical tests
- `app/classical/chi_square.py` (Westfeld–Pfitzmann): looks for the characteristic pair-of-values distribution of LSB replacement.
- `app/classical/rs_analysis.py` (Fridrich RS): estimates the embedding rate.
- `app/classical/sample_pair.py` (Dumitrescu SPA): another embedding-rate estimator.
- **Why keep them:** they are nearly free to run and still catch large plain LSB payloads that defeated the Colab-trained CNNs for some families.

### Payload structure check and threat analysis
- **Where:** `app/threat/extract.py`, `app/threat/analyze.py`.
- **Why:** turning "something is hidden" into "it is a PowerShell loader" is what makes the system useful.
- **How:** reads the leading LSB bits as a length-framed buffer, decodes base64/ZIP layers in memory, matches patterns for scripts and crypto addresses, maps to MITRE ATT&CK IDs. Nothing is executed; nothing is written to disk.

### Grad-CAM and the locator
- **Where:** `app/explain/gradcam.py`, `app/spatial_dl/locator.py`.
- **Why:** a heatmap of where the model "looked" is required for any security tool that must be audited.

---

## 7. Testing and quality

### pytest 9.1
- **What:** the Python test runner. 55 test files, roughly 900 tests pass on the last full run.
- **Why:** standard in Python, parametrisation and fixtures.
- **How:** `python -m pytest tests/`.
- **Advantage over `unittest`:** short, readable tests and a huge plugin ecosystem.

### pytest markers
- `requires_dataset`, `requires_checkpoint`, `requires_node` skip tests whose inputs are not present on a given machine, with a reason the test runner prints.

### pip-audit
- **What:** scans `requirements-lock.txt` for known vulnerabilities. Clean at the last run.

### Repository hygiene checker
- `tools/check_repo_hygiene.py` makes sure no secret, large binary or stray dataset slips into Git.

---

## 8. Reproducibility and deployment

### Docker (CPU image)
- **What:** `Dockerfile` plus `docker-compose.yml` build a Linux image with the exact pinned versions. Checkpoints are mounted, not baked in.
- **Why:** the exact environment can be reproduced on any machine.
- **How:** `docker compose up --build`, then `curl http://127.0.0.1:8000/health`.
- **Advantage:** isolates the Python environment from the host.

### GitHub Actions CI (`.github/workflows/ci.yml`)
- **What:** runs tests, dependency audit and the Docker build on every push.
- **Status:** the workflow exists; CI has not run yet because there is no remote.

### `requirements-lock.txt`
- The exact versions used, generated by `pip freeze`. `requirements.txt` keeps the loose ranges for development.

### `.env.example`
- Lists every environment variable the server reads (upload cap, model paths, CORS, decision policy file). No secrets in Git.

---

## 9. Notebooks and training

### Google Colab (SRNet TPU training)
- **What:** `StegoShield_Colab_TPU.ipynb` runs on Google Colab's free TPU.
- **Why:** we don't own a GPU; Colab is the free way to train.

### Kaggle (JPEG CNN v1 and v2)
- **What:** `StegoShield_Colab_JPEG_CNN_alaska2.ipynb` and `StegoShield_Kaggle_JPEG_CNN_alaska2_v2.ipynb`.
- **Why:** Kaggle gives longer sessions, two T4 GPUs and direct access to the ALASKA2 competition dataset.
- **Builder scripts:** `tools/build_*_notebook.py` regenerate the notebooks from the project source, so the notebook can never drift from the code it embeds.

### Data processing extras (not needed at runtime)
- `conseal`: J-UNIWARD, UERD and nsF5 stego simulators from the University of Innsbruck.
- `jpeglib`: lossless read/write of JPEG DCT coefficients.
- `numba` / `llvmlite`: JIT-compiled maths needed by conseal.

---

## 10. Datasets used

- **Custom PNG dataset** (44,000 images, 512 x 512 RGB) with hidden JavaScript, HTML, PowerShell, Ethereum addresses and URLs/IPs, in plain, base64 and zip variants.
- **ALASKA** (grayscale JPEG, quality 75).
- **ALASKA2** (colour JPEG at qualities 75 / 90 / 95, from the Kaggle competition).
- **NINJA** (897 real-world JPEG covers from phones, screenshots, websites and WhatsApp) — our independent clean set.
- **COCO val2017** and **DIV2K** — more independent clean images.

---

## 11. Automation and reporting

- **n8n workflow** (`automation/n8n/stegoshield_email_workflow.json`): a no-code alternative for the email check.
- **Python email scanner** (`tools/email_scanner.py`): the code-only equivalent, uses `imaplib` (standard library) and `httpx`.
- **ntfy** (optional): a free push-notification service; we send a popup to any phone with the ntfy app.
- **Word report builder** (one-off script in the scratchpad): used `docx` (npm) to convert `docs/project_report.md` into `docs/project_report.docx`.

---

## 12. One-slide version (for the viva)

| Layer | Tool | Why in one line |
|---|---|---|
| Language | Python 3.13 | Standard for AI and web |
| Deep learning | PyTorch, TorchVision | Our models (SRNet, EfficientNet-B0) |
| Classical ML | scikit-learn | DCTR + linear SVM, metrics, calibration |
| Numerics | NumPy, SciPy | Fast array maths and statistics |
| Images | Pillow, OpenCV | Decode, validate and resample |
| Charts | matplotlib | Grad-CAM and evaluation plots |
| Data tables | Pandas | Manifests and per-image results |
| REST API | FastAPI + Uvicorn | Fast, async, self-documenting |
| Validation | Pydantic | Type-safe requests and responses |
| HTTP client | httpx | Tests and the email scanner |
| Front end | vanilla HTML / CSS / JS + PWA | No framework, no build step |
| Tests | pytest | 55 files, ~900 tests |
| Reproducibility | Docker, requirements-lock, CI | Same bits everywhere |
| Training | Google Colab (TPU), Kaggle (GPU) | Free compute |
| Datasets | Custom PNG, ALASKA, ALASKA2, NINJA, COCO, DIV2K | In-domain + independent |
| Automation | FastAPI REST, Python email scanner, n8n | Three ways to feed images in |
| Explainability | Grad-CAM, payload-structure extractor | Why a verdict was reached |

---

## 13. How to answer common questions

- *"Why not TensorFlow?"* PyTorch is standard in the steganalysis literature and in current Anthropic/OpenAI/Meta research; checkpoints and papers are easier to reproduce.
- *"Why FastAPI, not Flask?"* FastAPI validates every request with type hints, generates Swagger automatically, and handles async for free. Flask does none of these.
- *"Why no React?"* The dashboard is one page. Vanilla HTML/CSS/JS loads in one request, works offline, and has no build step for a reviewer to install.
- *"Why keep classical tests when we have deep models?"* They are nearly free to run, interpretable, and catch large plain LSB payloads where the deep model has blind spots.
- *"Why Docker when it also runs natively?"* So that marker A on Linux and marker B on Windows see the same bits.
- *"Where is the data?"* Datasets are not in Git. The paths are listed in `docs/reproducibility.md`.
