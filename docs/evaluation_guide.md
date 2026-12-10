# StegoShield Evaluation Pipeline Guide

## Overview

The StegoShield Evaluation Pipeline provides a standardized, reproducible, and verifiable framework to measure the real-world performance of steganalysis detectors:
- **Classical Statistical Detectors**: Chi-Square attack, RS (Regular-Singular) Analysis, and Sample Pair Analysis (SPA).
- **Sequential (prefix) LSB Detectors**: Westfeld sequential chi-square over raster-order prefixes (`sequential_chi_square`) and an order-aware text test of the leading LSB stream (`prefix_lsb_text`).
- **Spatial Deep Learning Detector**: SRNet CNN operating on RGB images (with tiled 256x256 max-pooled inference).
- **Ensemble Detector**: Multi-branch decision fusion combining multi-channel classical analysis and spatial deep learning.

All models are evaluated on **comparable samples** under identical conditions with deterministic seeds, preventing bias and leakage.

---

## 1. Quick Start

### Evaluate All Available Detectors
To run a balanced evaluation on the held-out test split (e.g., 20 samples per class/algorithm):
```bash
python evaluate.py --manifest data/processed/manifest_test.csv --detectors all --max_per_class 20 --seed 42 --output_dir reports/evaluation
```

### Evaluate Specific Detectors
You can evaluate any subset of detectors by name (`chi_square`, `rs_analysis`, `sample_pair`, `sequential_chi_square`, `prefix_lsb_text`, `srnet`, `ensemble`). The two sequential detectors assume LSB replacement written from pixel (0, 0); `prefix_lsb_text` also assumes a text payload and is not a general steganalysis method (see [sequential_lsb_detector.md](sequential_lsb_detector.md)):
```bash
# Classical statistical detectors only:
python evaluate.py --detectors chi_square,rs_analysis,sample_pair --max_per_class 50

# Spatial SRNet and Ensemble only:
python evaluate.py --detectors srnet,ensemble --max_per_class 50

# Single detector:
python evaluate.py --detectors rs_analysis --sample_size 100
```

### Evaluate Mismatched Embedding Variants
Evaluate generalization against unseen encoding schemes:
```bash
# Base64-encoded stego payloads:
python evaluate.py --manifest data/processed/manifest_test_b64.csv --detectors all --max_per_class 20 --output_dir reports/eval_b64

# Zip-compressed stego payloads:
python evaluate.py --manifest data/processed/manifest_test_zip.csv --detectors all --max_per_class 20 --output_dir reports/eval_zip
```

---

## 2. Command-Line Arguments Reference

| Argument | Type | Default | Description |
|---|---|---|---|
| `--manifest` | `str` | `data/processed/manifest_test.csv` | Path to test manifest CSV file containing image paths and labels. |
| `--val_manifest` | `str` | `None` | Path to validation manifest CSV for threshold tuning and calibration (leaves test untouched). |
| `--detectors` | `str` | `all` | Comma-separated list of detectors or `all`. Options: `chi_square`, `rs_analysis`, `sample_pair`, `srnet`, `ensemble`. |
| `--max_per_class` | `int` | `None` | Caps samples per `(label, algorithm)` group for fast, balanced benchmarking. |
| `--sample_size` | `int` | `None` | Caps total number of random samples across the manifest. |
| `--seed` | `int` | `42` | Random seed for deterministic sample selection and ordering. |
| `--threshold_strategy` | `str` | `default` | Validation strategy: `default` (0.50), `max_f1`, `min_pe`, `target_fpr`, or `balanced`. |
| `--target_fpr` | `float` | `5.0` | Target FPR percentage for `target_fpr` threshold strategy. |
| `--uncertainty_margin` | `float` | `0.05` | Margin $\pm \delta$ around threshold reporting `UNCERTAIN` for borderline cases. |
| `--calibrate` | `flag` | `False` | Fit probability calibration on validation data and report Brier/ECE scores. |
| `--calibration_method` | `str` | `platt` | Method: `platt` (logistic regression / sigmoid) or `isotonic` (non-parametric). |
| `--compute_ci` | `flag` | `False` | Compute 95% bootstrap confidence intervals for primary metrics. |
| `--check_integrity` | `flag` | `False` | Audit cross-split cover leakage and duplicate image hashes before running. |
| `--output_dir` | `str` | `reports/evaluation` | Directory where output JSON, CSV, and Markdown files are saved. |
| `--srnet_weights` | `str` | `models/spatial_srnet.pt` | Path to spatial SRNet checkpoint file. |
| `--single_crop` | `flag` | `False` | Uses single top-left 256x256 crop instead of 4-tile whole-image inference. |
| `--exclusions` | `str` | `data/split_exclusions.json` | Split-hygiene exclusion list for the subsets in §4 (a missing default file means no subsets). |
| `--no_exclusions` | `flag` | `False` | Report all images only, without the split-hygiene subsets. |

---

## 3. Metrics Computed

The pipeline calculates:
1. **Accuracy (%)**: Overall ratio of correct classifications against the evaluated subset.
2. **Majority Baseline Accuracy (%)**: Accuracy achieved by always predicting the dominant class. A detector must beat this baseline to demonstrate meaningful signal.
3. **Precision (%)**: Positive predictive value ($\text{TP} / (\text{TP} + \text{FP})$).
4. **Recall / TPR (%)**: Sensitivity or true positive rate ($\text{TP} / (\text{TP} + \text{FN})$).
5. **False Positive Rate (FPR %)**: False alarm rate on clean images ($\text{FP} / (\text{FP} + \text{TN})$).
6. **False Negative Rate (FNR %)**: Miss rate on stego images ($\text{FN} / (\text{FN} + \text{TP})$).
7. **F1-Score**: Harmonic mean of precision and recall.
8. **Detection Error Rate ($P_E$)**: Standard steganalysis metric defined as $P_E = 0.5 \times \text{FPR} + 0.5 \times \text{FNR}$. $0.0$ is perfect detection, $0.5$ is chance.
9. **ROC-AUC**: Area under the ROC curve. Computed safely; returns `None` when only a single class is present or scores are degenerate.
10. **Confusion Matrix**: Structured counts of True Positives (TP), False Positives (FP), True Negatives (TN), and False Negatives (FN).
11. **Inference Latency & Throughput**: Mean, median, p95 latency per image (ms) and throughput in frames per second (fps).
12. **Payload Estimation MAE**: Mean Absolute Error between detector-estimated embedding rate and true embedding rate (`payload_bpp`).

---

## 4. Stratified Analysis

Results are automatically grouped into:
- **By Image Format**: Verification across container file types (e.g. `PNG`, `BMP`).
- **By Payload Family / Algorithm**: Separate performance on real script payloads:
  - `js`: JavaScript payload.
  - `html_js`: JavaScript embedded in HTML.
  - `powershell`: PowerShell reconnaissance script.
  - `ethereum`: Ethereum cryptocurrency wallet address (micro-payload).
  - `url_ip`: C2 URL / IP address (micro-payload).
  - `clean`: Unmodified cover images.
  *(Each stego family is paired with clean covers so TPR, FPR, and ROC-AUC are defined).*
- **By Embedding Variant**: Matched `plain` vs mismatched `b64` and `zip`.
- **By Payload Rate Bins**: Discrete bins from micro-payloads ($< 0.01$ bpp) to high payload ($\ge 0.12$ bpp).
- **Split-hygiene subsets** (`hygiene_subsets` in `evaluation_results.json`, `hygiene` column in `predictions.csv`): `deleaked` drops every test image on one of the 20 covers that also appear in train/val (this is the headline figure); `deleaked_bit0_scope` also drops the 151 stego images whose payload changes bit 1; `two_plane_stego` reports those 151 alone. The overall table still covers all images. See `docs/reproducibility.md` §3 and `app/evaluation/exclusions.py`.

---

## 5. Generated Output Artifacts

Running the pipeline outputs three machine-readable and human-readable files in the `--output_dir`:
1. `evaluation_results.json`: Full nested dictionary containing execution metadata (hardware, OS, Python version, duration), dataset demographics, overall metrics, confusion matrices, latency statistics, and all stratified breakdown tables.
2. `predictions.csv`: Tabular per-image record containing sample index, relative path, cover ID, ground-truth label, algorithm, variant, format, payload rate, and each detector's prediction, confidence score, estimated payload, and latency.
3. `evaluation_report.md`: Human-readable Markdown summary report with comparison tables.

---

## 6. Python API Usage

The pipeline can also be called programmatically:

```python
from app.evaluation import StegoEvaluationDataset, EvaluationPipeline

# 1. Load dataset with deterministic subsampling
dataset = StegoEvaluationDataset(
    manifest_path="data/processed/manifest_test.csv",
    max_per_class=20,
    seed=42
)

# 2. Configure pipeline with desired detectors
pipeline = EvaluationPipeline(
    dataset=dataset,
    detectors=["chi_square", "rs_analysis", "sample_pair", "srnet", "ensemble"],
    output_dir="reports/custom_eval"
)

# 3. Execute evaluation
results = pipeline.run()

# 4. Access metrics programmatically
ensemble_overall = results["detectors"]["ensemble"]["overall"]
print(f"Ensemble Accuracy: {ensemble_overall['accuracy']}%")
print(f"Ensemble FPR: {ensemble_overall['false_positive_rate']}%")
print(f"Ensemble F1: {ensemble_overall['f1_score']}")
```

---

## 7. Error Handling & Validation Rules

- **Missing Datasets**: If a manifest or image directory is absent, `DatasetManifestError` or `DatasetImageError` is raised with a descriptive resolution message.
- **Missing Checkpoints**: If model weights (such as `models/spatial_srnet.pt`) are missing, `DetectorModelError` is raised immediately before running evaluation, preventing unverified random weights from running silently.
- **Corrupted Images**: If an image cannot be read or processed, an error is recorded per sample without crashing the entire batch run.
