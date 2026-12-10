# StegoShield: End-to-End Working of the Project and Models

A single reference that follows an image from the moment a user drops it on the dashboard to the moment the verdict,
threat triage and (optionally) a cleaned copy come back. Every step says where the code lives.

Three audiences:

- a **presenter** reading one section at a time;
- an **examiner** asking "how does your system decide?";
- a **new developer** who needs to see the whole pipeline on one page.

---

## 1. The journey of one image (overview)

```
                                 +---------------------+
                                 |   Dashboard / API   |   (upload: PNG, BMP, JPEG)
                                 +----------+----------+
                                            |
                                            v
                      +---------------- Validation ----------------+
                      | size, type, dimensions, pixels, decoded    |
                      | by Pillow -> RGB NumPy array               |
                      +---------------+--------------------------- +
                                      |
                                      v
             +----------- Four detector branches (parallel) -------------+
             |  Classical | Spatial DL  |  JPEG DL  | Payload-structure  |
             |  chi-square|  SRNet      |  DCTR+SVM |  LSB text extractor|
             |  RS, SPA   |  (per tile) |  JPEG CNN |  (framed buffer)   |
             +------------+-------------+-----------+--------------------+
                                      |
                                      v
                              Ensemble fusion
                      (SRNet 0.6, classical 0.4, JPEG by rule)
                                      |
                                      v
                              Decision policy
                 (payload rule -> abstain rules -> score band)
                                      |
                                      v
          +----- Response: verdict + score + reasons + evidence -----+
          |  threat triage (if payload found)   Grad-CAM heatmap     |
          |  report HTML / JSON (saved 60 min)   /disarm available   |
          +----------------------------------------------------------+
```

**Headline file to open on stage:** `app/ensemble/fusion.py` (`EnsembleDetector.analyze`) is the single function
that runs this whole pipeline for one upload.

---

## 2. HTTP endpoints

Every endpoint is defined in `app/main.py`.

| Method | Path | What it does |
|---|---|---|
| POST | `/analyze` | Main entry: upload an image, get the verdict and all the evidence. |
| POST | `/disarm` | Return a copy of the image with the LSB plane cleared and verified empty. |
| POST | `/localize` | Score every tile and return a whole-image region heatmap. Experimental. |
| POST | `/explain/tile` | Score and heat a user-chosen tile for the Grad-CAM view. |
| GET  | `/reports/{id}.html` | Printable, self-contained report for an analysis. |
| GET  | `/reports/{id}.json` | The same evidence as JSON. |
| POST | `/report` | Build a report from a result the caller sends back (stateless). |
| GET  | `/health` | Liveness (always 200 when the process is up). Lists which detectors are loaded. |
| GET  | `/ready` | Readiness: 200 only when the required models are loaded. |

**Safety rails on every request:** 20 MB upload cap, type and image-format check, rejected formats listed in the
response, and the analysis runs behind a model lock so one image is scored at a time.

---

## 3. Input validation

**File:** `app/image_validation.py`

A request fails fast with a 4xx when anything is wrong:

- Not an image, wrong extension or wrong magic bytes -> **415**.
- Over 20 MB (streamed check, catches chunked bodies too) -> **413**.
- 16-bit, bilevel, float or formats we never trained on (GIF, TIFF, WebP) -> **400**.
- Over the max pixel count (default 100 MP) -> **413**.

What survives is handed on as a NumPy RGB array (uint8) plus the original bytes (for JPEG DCT access).

---

## 4. The four detector branches

### 4.1 Classical statistical tests (`app/classical/`)

Fast, interpretable, nearly free to run. Each returns a payload-rate estimate or a p-value.

| Test | File | What it looks for |
|---|---|---|
| Chi-square (Westfeld–Pfitzmann) | `chi_square.py` | The characteristic flattening of value-pair histograms that LSB replacement produces. |
| RS analysis (Fridrich) | `rs_analysis.py` | Flips LSBs in test groups and watches how the "regular" and "singular" group counts change. Returns an estimated embedding rate. |
| Sample Pair analysis (Dumitrescu) | `sample_pair.py` | Counts transitions between neighbouring pixels in a way that is biased when LSBs are replaced. |

**Fusion vote:** the three outputs become a single "classical signal" (0, 0.5 or 1) and feed into the score.

**Why keep them when we have neural models?** On this project's dataset, RS still catches the large plain-text
scripts that the first SRNet missed; combining the two covers more ground than either alone.

---

### 4.2 Spatial deep model: SRNet (`app/spatial_dl/`)

**File:** `app/spatial_dl/model.py` (the 12-layer residual network), `app/spatial_dl/predict.py` (the inference).

**Idea.** LSB changes are tiny per-pixel noise. The network learns to amplify that noise and ignore natural image
content.

**Architecture.**
- Three un-pooled "front-end" layers extract noise residuals.
- Eight residual blocks (two convolutions each, with batch norm and skip connections) learn higher-level features.
- A final global pool and a two-class head.
- Input: a 256 x 256 RGB tile (3 channels, not grayscale, because payloads here are in all three LSB planes).

**Why residual blocks?** The LSB signal is at the noise floor. Pooling and striding destroy it; residual (`y = x + f(x)`)
layers preserve the earlier features all the way through.

**Tiling at inference.**
- `predict_spatial_dl` splits the uploaded image into non-overlapping 256-pixel tiles.
- Each tile is scored.
- The image's score is the **maximum tile score**, with near-uniform tiles skipped (otherwise a flat black border
  would push the score up without being evidence).
- The winning tile's position is recorded for Grad-CAM.

**Why max, not mean?** A payload hides in one patch, not everywhere. The max tile is the one that caught it.

**Robust variant.** A second checkpoint, `spatial_srnet_robust.pt`, trained with on-the-fly stego variants (shift,
scattered, encrypted). It scores higher on the test set (AUC 0.9999) but is kept **report-only** until it is
re-fitted into the decision policy.

---

### 4.3 JPEG branch (`app/jpeg_dl/`)

Two JPEG detectors sit side by side; the decision policy picks which gets to decide.

#### DCTR + Linear SVM
- **File:** `app/jpeg_dl/dctr.py` (features), `app/jpeg_dl/dctr_detector.py` (loader and scorer).
- **How:** DCTR (Discrete Cosine Transform Residual) extracts a feature vector from the JPEG DCT coefficients. A
  **linear SVM** (`sklearn.svm.LinearSVC`), trained on ALASKA JPEGs at quality 75, classifies the vector.
- **Why linear:** DCTR is already in a space where a linear boundary works, so a kernel SVM gains nothing while
  costing a lot more to serve.
- **Scope:** grayscale, quality 75, 512 x 512 JPEGs. Outside that scope the detector still returns a number but is
  shown as information-only.
- **Test AUC on ALASKA:** 0.923 (0.918-0.928).

#### JPEG CNN (EfficientNet-B0)
- **File:** `app/jpeg_dl/cnn_detector.py`.
- **How:** TorchVision's EfficientNet-B0 trained on ALASKA2 (colour JPEGs at qualities 75/90/95). Scores are
  averaged over 1/2/4/8 geometric views (TTA).
- **Why EfficientNet-B0:** small enough for CPU inference, big enough to beat classical DCTR features.
- **Status:** v1 trained; its gate failed narrowly at every quality, so the model may clear or abstain but never
  flag. v2 (full-resolution stem, longer schedule) built; final result pending.

**What the branch is allowed to say.** The decision policy's JPEG rule has four options per JPEG quality:
- **decides CLEAN and STEGO** (not currently granted anywhere),
- **decides CLEAN or UNCERTAIN** (DCTR has this at quality 75; v2 CNN will have it per quality once the gate passes),
- **shown for information** (anything outside the training scope),
- **not applicable** (non-JPEG inputs).

---

### 4.4 Payload-structure check (`app/threat/extract.py`)

Not a classifier. It tries to **read** what might be hidden.

- Reads the LSB bits of pixel (0,0) outward.
- Searches six channel orders, two bit orders, three header lengths (u64 big-endian, u32 big-endian, u64 little-endian).
- Interprets what it finds as ASCII, UTF-8, UTF-16 (LE or BE) text, or a ZIP container.
- Returns an **evidence score E** (how convincingly text was recovered); E >= 5 is called "readable text found".

**Why keep it when the deep model already flags stego?** This is the one branch that gives an actionable answer
("it is a PowerShell command") instead of just "something looks wrong". It is also the only branch that can
override the fusion verdict upward (see the decision policy below).

---

## 5. Ensemble fusion

**File:** `app/ensemble/fusion.py` (`fuse_scores`).

**Formula.** Each branch produces a score in [0, 1]. The combined signal is a weighted sum:

```
combined = 0.60 * SRNet  +  0.40 * classical    (both available)
combined = SRNet                                (classical missing)
combined = classical                            (SRNet missing)
combined = JPEG-rule score                      (JPEG inputs decided by the JPEG rule)
```

- Weights are fixed, chosen so SRNet has the louder voice when it is confident but classical can still carry a
  decision when SRNet is unsure.
- A branch that is "not applicable" (JPEG CNN on a PNG, SRNet on a 128 px image) is excluded with a reason that is
  shown in the response.
- Each branch's **contribution** (`score x weight`) is reported, so the dashboard can show "where the number came
  from" as a stacked bar.

The combined score is **not** a probability. The decision policy converts it (and the other evidence) into a verdict.

---

## 6. Decision policy

**File:** `app/ensemble/decision_policy.py` (`decide`), policy file `models/decision_policy.json` (currently
`abstain-v4`).

Rules run in this order; the first that fires wins.

1. **Payload rule.** If the payload extractor returned E >= 5 (readable text was recovered), the verdict is
   **STEGO DETECTED** regardless of other branches, and the reason is marked `payload_override`.
2. **Abstain rules.** Any of these produces **UNCERTAIN** with a visible reason:
   - borderline score (strictly between the clean and stego lines),
   - a required detector is unavailable or returned a non-number,
   - unsupported input (JPEG outside the JPEG rule's scope, under 256 px in either dimension),
   - detected nearest-neighbour upscaling (an upscaled image breaks the model's noise statistics),
   - the policy file does not match the loaded SRNet (`policy_not_validated`).
3. **Score band.** Below the clean threshold is **NO STEGO DETECTED**. At or above the stego threshold is
   **STEGO DETECTED**, **unless** `band_decides_stego` is false (the current setting), in which case a high score
   alone becomes **UNCERTAIN** with reason `band_only_evidence`.

### Why four verdicts (CLEAN, UNCERTAIN, STEGO, ERROR)

Raw scores are not probabilities, and this is a security tool. "Unsure" has to be a first-class answer so the
system does not have to guess when the evidence is weak.

### How the thresholds were chosen

- Scored validation images once, picked a lower threshold at the chosen false-alarm rate and an upper threshold at
  the chosen miss rate (`app/evaluation/thresholding.py`).
- Froze the thresholds **before** touching the test set.
- Policy versions are named `abstain-v2`, `abstain-v3`, `abstain-v4`; each ships with its own validation record so
  the file explains itself.

### Why the "high score alone is UNCERTAIN" rule exists

On outside clean images (NINJA), the first policy produced false alarms on **12.2%** of them. Switching to
`band_decides_stego=false` reduced that to **1 of 897**, at the cost of moving 15.1% of them to UNCERTAIN. We
measured that trade-off openly and chose correctness over coverage.

---

## 7. Explainability

### 7.1 Grad-CAM (`app/explain/gradcam.py`)
- After the spatial model scores a tile, Grad-CAM takes the gradient of the "stego" class with respect to the final
  convolutional layer and multiplies it by the feature maps to make a heatmap.
- The dashboard shows the heatmap over the scored tile, so the viewer can see where the model "looked".
- A draggable tile lets the user re-score any 256 x 256 window (`POST /explain/tile`).

### 7.2 Region map (`app/explain/localization.py`, `POST /localize`)
- Scores every tile of the image at once; renders them as an overlay with per-tile scores and a whole-image heat.
- **Experimental:** it never changes the verdict and is shown in its own panel.

### 7.3 Payload locator (`app/spatial_dl/locator.py`)
- A U-Net that predicts a mask of pixels suspected to carry the payload. Trained in `StegoShield_Colab_Models.ipynb`.
- Report-only output, shown as a translucent overlay.

---

## 8. Threat analysis and disarm (`app/threat/`)

Everything static; nothing is executed.

### 8.1 `extract.py`
Already covered in 4.4. Framed-text layouts are tried; recovered bytes become candidate payloads.

### 8.2 `analyze.py`
Classifies the candidate payload:
- **Content type:** PowerShell, JavaScript, HTML/JS, crypto address (Ethereum, Bitcoin), URL/IP, plain text, or
  binary.
- **Decoding layers:** base64, hex, ZIP (with entry/size/ratio caps so a zip-bomb cannot blow up memory).
- **Capability tags:** 8 rule groups (download-and-execute, in-memory execution, obfuscation, persistence, defence
  evasion, drive-by, scripting, ...).
- **MITRE ATT&CK IDs:** mapped from the capabilities (e.g. T1105, T1059, T1027, T1055, T1547.001, T1562.001).
- **Indicators:** URLs, IPs and domains are **defanged** before display (so `hxxp://` instead of `http://`).

**The recovered text is never shown, logged or saved** — this was a rule we added after Windows Defender flagged
development files containing payload text. Only its hash, type and summary leave memory.

### 8.3 `disarm.py` and `POST /disarm`
- Returns a PNG with the LSB plane set to **0** (mode `zero`). We tested `random` once and it made every image
  look like stego to our own detectors, so we dropped it.
- Verifies the result: no framed payload and no readable text before returning.
- Headers carry the input and output SHA-256 and the PSNR (image quality, typically ~53 dB).

---

## 9. Reporting (`app/reports.py`)

- Each `/analyze` call produces an **analysis record** kept in server memory for 60 minutes (max 50 records).
- `GET /reports/{id}.html` renders a printable, self-contained HTML page (no scripts, inline styles only, strict
  CSP). `GET /reports/{id}.json` returns the same evidence as JSON.
- The record includes: input facts (name, size, format, SHA-256), per-branch results, thresholds and
  calibration, decision reasons, threat analysis if any, and the policy version in force at that moment.

---

## 10. Dashboard (`app/static/`)

- Vanilla HTML + CSS + JavaScript, no framework and no build step.
- Light and dark themes with a system-follows switch.
- Service worker for offline shell and PWA install (Android share target too).
- The result card shows the verdict, a score meter against the actual flag line, the "what decided this" sentence,
  and three collapsible sections: **Detector details**, **Analysis record** and the experimental **Suspicious regions**.
- A **Grad-CAM** tile overlay with a slider for opacity.
- A **Download disarmed copy** button appears when stego is detected and a payload is recovered.

---

## 11. Life of a sample request (concrete trace)

Upload a plain PNG with a hidden PowerShell script:

```
1. POST /analyze (multipart file)
2. image_validation -> PNG, 512x512, 196,874 bytes, SHA-256 ...
3. _run_classical    -> chi_square p=0.000, rs=0.512 (strong), spa=0.47 => classical score 1.0
4. _run_spatial      -> 4 tiles scored, tile (0,0) = 0.98 (winner)
5. _run_jpeg         -> not applicable (PNG input)
6. _run_payload_structure -> E=140.7, "PowerShell command" recovered (bytes kept in memory only)
7. fuse_scores       -> combined = 0.6*0.98 + 0.4*1.0 = 0.988
8. decision_policy.decide
      - payload rule matches (E>=5) -> verdict STEGO_DETECTED, rule=payload_override
9. threat_analysis   -> content_type=powershell, capabilities=[download_and_execute, in_memory_exec],
                        attack_ids=[T1059.001, T1105, T1027.003], indicators=[hxxps://evil.example/x]
10. Grad-CAM         -> heatmap for tile (0,0), saved as PNG for the explain overlay
11. Report stored under analysis_id req_<ts>_<rand>, expires in 60 minutes
12. JSON response: verdict, confidence 0.988, decision block, branch_results, threat_analysis,
                   report.html_url, report.json_url
13. Dashboard renders: red "Potential hidden data detected", meter at 0.99, PowerShell triage block,
                       "Download disarmed copy" button, Grad-CAM overlay below
```

---

## 12. How the models were trained

| Model | Dataset | Platform | Notes |
|---|---|---|---|
| SRNet (run2) | Custom 44k PNG set | Google Colab TPU | 10 epochs, Adam, cross-entropy, early stop on validation AUC. Checkpoint `spatial_srnet.pt` sha256 e10dbbaa... |
| SRNet robust | Same set + synthetic variants (shift, scatter, encrypted, LSB-match, upscaled negatives) | Colab, CUDA | 20 epochs, AdamW. Checkpoint `spatial_srnet_robust.pt`. Report-only. |
| StegoLocator (U-Net) | Same + the synthetic variants | Colab, CUDA | 20 epochs. Checkpoint `stego_locator.pt`. Report-only. |
| JPEG DCTR SVM | ALASKA (grayscale, QF75) | Local CPU | DCTR features + `LinearSVC`, C chosen on validation (C=0.1). |
| JPEG CNN v1 | ALASKA2 (colour, QF75/90/95) | Colab GPU | EfficientNet-B0, AdamW, one-cycle LR, early stop, TTA on inference. |
| JPEG CNN v2 | ALASKA2 | Kaggle T4 x2 | Full-resolution stem, longer schedule. Started from v1. Result pending. |

---

## 13. Testing matrix

- **Unit tests** for every detector (shapes, invariants, edge cases).
- **API tests** for every endpoint (status codes, size limits, bad input, policy fields).
- **Pipeline tests** for the whole `EnsembleDetector.analyze` with mock models.
- **Report tests** that the HTML has no scripts, that CSP headers are present, and that the JSON matches the HTML.
- **Dashboard tests** that element IDs, CSS selectors and the service-worker version are consistent.
- **Hygiene tests** that detect data-split leakage, near-duplicate covers and label-correlated metadata.
- Last full run: **909 passed, 1 skipped**. Later work added subset-tested changes.

---

## 14. What a reviewer may ask you to show live

1. Open the dashboard, upload a known stego PNG, point out the red banner, the score meter and the Grad-CAM.
2. Click **Download disarmed copy**, re-upload the disarmed image, and show that it is now clean.
3. Switch to a JPEG that is out of scope and show the honest **UNCERTAIN** with the reason.
4. Open `/health` and `/ready` in another tab and explain the difference.
5. Open `/docs` (the FastAPI Swagger page) and show every endpoint and its schema.
6. Open `docs/project_report.md` to show the measured numbers.

---

## 15. Known weak points to say out loud (not to hide)

- The classical tests miss short payloads (`ethereum`, `url_ip`, `powershell` as pixel bits) — handled by the deep
  model and the payload extractor.
- The first SRNet is weak on small payloads; the robust SRNet fixes this but is not in the verdict yet.
- Nearest-neighbour upscaling raises false alarms (we abstain on detected upscaling, but bicubic is not caught).
- JPEG CNN v2 is not yet in production; v1 and DCTR cover grayscale QF75 only.
- The tuning sets (NINJA, COCO/DIV2K) have now been seen by the policy, so a further change needs fresh data.
- A CLEAN result is **not** a safety guarantee.
