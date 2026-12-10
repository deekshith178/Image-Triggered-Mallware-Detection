# Reproducibility: environment, models, data and seeds

Recorded 2026-10-16. Everything here was measured in this checkout unless marked otherwise.

## 1. Software environment

| Item | Value | Where recorded |
|---|---|---|
| Python | CPython 3.13.1 (Windows 11). Docker and CI use 3.13 as well. | `Dockerfile`, `.github/workflows/ci.yml` |
| Exact package versions | 64 pinned packages, incl. torch 2.14.0 (CPU), fastapi 0.141.1, starlette 1.6.0, numpy 2.5.3, pillow 12.3.0, scikit-learn 1.9.1 | `requirements-lock.txt` |
| Loose version ranges | for people adapting the project | `requirements.txt` |
| Frontend | Static HTML/CSS/JS in `app/static/`, served by FastAPI. **No build step and no npm packages.** Node.js (v24 here) is only used by tests. | `tests/test_dashboard_view.py` |
| GPU environment | `.venv-gpu` (torch 2.14.0+cu126, GTX 1650) for large batch inference only. It is not needed to run, test or deploy the API. | PROGRESS.md |

Reinstall the verified environment:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements-lock.txt
```

On Linux or macOS use `.venv/bin/python`. The CPU index matters on Linux. Without it, pip installs the CUDA build of torch plus several GB of NVIDIA libraries.

To regenerate the lock after an upgrade, run `pip freeze --exclude pip --exclude setuptools`, then restore the header comment. After that, run the suite and `pip-audit` (§6).

## 2. Model checkpoints

Weights are **not in Git** (`*.pt` is ignored) and are **not baked into the Docker image**; they are mounted at run time.

| File | SHA-256 | Size | Origin |
|---|---|---|---|
| `models/spatial_srnet.pt` | `e10dbbaa473d6ad61912cad15a0ce625c2eeeae007b8c8ad10b10c2e3aace3a1` | 16,792,644 B | Colab TPU run `srnet-tpu-256-run2` from `StegoShield_Colab_TPU.ipynb` (generator: `tools/build_colab_notebook.py`). Best epoch 4. |
| `models/spatial_srnet_history.json` (in Git) | `252ece66ed0a3fb5e0b30ef0421f654c2eb2b0b56ca3950ce5854e38465019b1` | 7,776 B | Training history of the same run |
| `models/jpeg_dl.pt` | — | — | **Does not exist.** No JPEG-domain data, so the JPEG branch is untrained and unvalidated. |

Training configuration stored in the checkpoint/history:

- Architecture: SRNet, 3 input channels (RGB).
- Input: 256 px top-left crop.
- Optimisation: batch 16, lr 1e-4, weight decay 1e-4, patience 10, 30-epoch budget; selection metric val ROC-AUC.
- Seed 42.
- Runtime: torch 2.9.0+cpu with torch_xla 2.9.0 on a single TPU device; 2,153 s total.

Result at the best epoch:

- Val AUC 0.742, val accuracy 73.26%.
- Majority-class baseline 75.0%, so the run does **not** beat the baseline on accuracy (`beats_baseline: false`).

Verify a copy:

```bash
python -c "import hashlib;print(hashlib.sha256(open('models/spatial_srnet.pt','rb').read()).hexdigest())"
```

Every analysis report also records this hash, in its `models` section.

**Checkpoint safety:**

- The serving path loads checkpoints with restricted unpickling (`app/checkpoints.py`, `torch.load(weights_only=True)`).
- Only `torch.torch_version.TorchVersion` is allowlisted, because the training scripts record it.
- A checkpoint that needs any other global is refused.
- `STEGOSHIELD_ALLOW_UNSAFE_CHECKPOINTS=1` overrides this for a file you trust; the override is logged.
- Offline tools (`app/robustness/pipeline.py`, the Colab notebook) still use full unpickling on files they produced themselves.

## 3. Dataset provenance and licensing

| Item | Value |
|---|---|
| Archive | `dataset.zip`, 1,620,753,281 B, SHA-256 `f18bf40ea100ee6d93f8cd0f3efb83889a0d41308dac33c5ce54e61f9c1497b1` |
| Extracted | `dataset/` (the junction `archive (1)` points to it) |
| Summary table | `dataset/dataset_information.csv`, SHA-256 `575ef615983d5504d5380d9c38d23d3c15c823c079d8edab6e8369449ebbc5c8` |
| Origin | Supplied by the project owner. **The original author, source URL and licence are not recorded anywhere in this repository.** |
| Licence | **Unknown.** Do not redistribute the images, or models and results derived from them, until the owner confirms the terms. The trained checkpoint inherits this uncertainty. |

Split counts (from `dataset_information.csv`, matching the file counts on disk):

| | Train | Val | Test |
|---|---:|---:|---:|
| Clean | 4,000 | 2,000 | 2,000 |
| JavaScript | 2,363 | 1,214 | 1,188 |
| JavaScript in HTML | 2,284 | 1,162 | 1,167 |
| PowerShell | 2,468 | 1,213 | 1,164 |
| Ethereum addresses | 2,473 | 1,193 | 1,247 |
| URL/IP addresses | 2,412 | 1,218 | 1,234 |
| Total | 16,000 | 8,000 | 8,000 |

`test/stego_b64` and `test/stego_zip` (6,000 each) re-embed the same 2,000 test covers with base64 and hex-encoded zip payloads.

The splits come pre-made in the archive; no split seed applies to them. Measured facts about the embedding and a known container leak (clean covers are RGBA + metadata; stego files are RGB) are in `docs/sequential_lsb_detector.md` and `docs/robustness_testing.md`.

### Split hygiene (measured 2026-10-22)

`tools/audit_split_hygiene.py` (module `app/evaluation/split_hygiene.py`) decodes all 44,000 distinct manifest images as the detectors do (`convert('RGB')`, alpha dropped) and checks pixels, not files. Pass rule, fixed before the run: every row readable, labels match folders, no exact pixel duplicate across train / val / test, no confirmed cross-split near duplicate (perceptual hash ≤ 6 of 64 bits and PSNR ≥ 30 dB), every stego image a bit-0-only change of its cover. Evidence: `reports/split_hygiene/` (`summary.md`, `summary.json`, `per_image.csv`, `near_duplicate_candidates.csv`, `run.log`).

**Result: FAIL**, on three checks:

- **Cross-split cover leakage: 23 confirmed near-duplicate cover pairs**, 2 of them pixel-identical (test 04376 = train 03895, test 05485 = val 06966). Pairs: 20 test–train, 2 train–val, 1 test–val; most share 95–100% of pixels. **20 test covers** (1.0%) have a copy in train or val, so 20 clean and 60 stego test images per test manifest are not independent. Re-scoring the deployed policy's test decisions without them (`reports/decision_policy/test_decisions.csv`, "fitted policy" column): FPR 0 / 1,980, FNR 1 / 5,940, the same as on all 8,000 (the one miss is not on a leaked cover). The earlier "0 shared covers" result compared cover IDs only.
- **151 stego images change bit 1 as well as bit 0**, all in the mismatched sets: test_b64 js 125, html_js 17; test_zip html_js 9. Their payloads exceed the 1-bit capacity (349,637–404,781 LSB changes of 786,432); the overflow is written into bit 1 from sample 0. No bit above 1 changes. These are genuine stego images, but outside the stated "bit-0 LSB replacement" scope; the 142 test_b64 cases are the truncated payloads found on 2026-10-17. Train, val and plain test pairs are all bit-0 only (35,849 valid pairs overall).
- Within-split exact duplicates (not leakage): 24 groups, e.g. six identical test covers 04247–04253, and test stego `image_05516_eth_1` = `_eth_2` in each test manifest (same cover, same payload).

Confirmed again on all images: clean covers are RGBA PNG with `Software`/`dpi` (some `Title`/`Author`/`Copyright`) metadata, stego files RGB with none, all 512 × 512; median file size differs by class (e.g. train 26,966 vs 52,146 B). Detectors must keep using decoded RGB pixels only.

Not changed: labels, splits, manifests, thresholds and models.

**Exclusion list (decided 2026-10-22).** `data/split_exclusions.json` (tracked) lists the 20 leaked test covers (with every match) and the 151 two-plane stego images. Rebuild it from an audit run without rescanning:

```bash
.venv/Scripts/python tools/audit_split_hygiene.py --exclusions_from reports/split_hygiene --write_exclusions data/split_exclusions.json
```

`app/evaluation/exclusions.py` turns it into four subsets, which `evaluate.py` (`app/evaluation/pipeline.py`), `tools/compare_decision_policies.py` and `tools/evaluate_decision_policy.py` report side by side by default (`--exclusions <file>` to choose another list, `--no_exclusions` for the old output):

| Subset | Contents |
|---|---|
| `all` | every evaluated image (the historical number) |
| `deleaked` | without every test image on a leaked cover: clean cover plus all its stego versions, in test, test_b64 and test_zip. **Headline figure.** |
| `deleaked_bit0_scope` | de-leaked, also without the two-plane stego images (the stated bit-0 scope) |
| `two_plane_stego` | the two-plane stego images alone: detection rate only, still positives |

Only test images are excluded. Their train/val partners were already used for training and for fitting thresholds, and validation fitting is unchanged. A leaked cover affects 20 clean and 60 stego images per test manifest.

The same facts are in `models/provenance.json`. Analysis reports read that file (override the location with `STEGOSHIELD_PROVENANCE_FILE`).

**Keep data out of Git and images:**

- `.gitignore` excludes `dataset/`, `*.zip`, `archive (1)`, `*.pt`, `data/processed/`, `logs/`, `reports/*` and `app/explain/output/`.
- `.dockerignore` excludes the same plus `models/`.
- `python tools/check_repo_hygiene.py` fails if anything large, private or secret-looking would be committed. CI runs it on every push.

## 4. Random seeds

| Where | Seed | Notes |
|---|---|---|
| SRNet training (notebook / `app.spatial_dl.train`) | 42 (`CONFIG['seed']`) | Seeds torch; augmentation draws from torch so DataLoader workers differ. TPU runs are not bit-for-bit deterministic. |
| `evaluate.py` (`app/evaluation/cli.py --seed`) | 42 | Subsampling and bootstrap |
| `evaluate_robustness.py` (`app/robustness/cli.py --seed`) | 42 | Cover selection and transform parameters |
| `data/split_dataset.py --seed` | 42 | Only for re-splitting raw data; the shipped dataset is pre-split |
| API inference | n/a | Deterministic for a given checkpoint and input on CPU; no sampling |

## 5. Configuration

All runtime settings are environment variables with safe defaults. They are listed in `.env.example` and read in `app/config.py` (plus `app/reports.py` for retention and provenance).

The service needs **no secrets**: it has no API keys, tokens or passwords. Fusion weights (0.60/0.40) are code constants in `app/ensemble/fusion.py`, not configuration. The final-verdict thresholds come from the decision policy file `STEGOSHIELD_DECISION_POLICY_FILE` (default `models/decision_policy.json`, fitted on validation data by `tools/evaluate_decision_policy.py`); without it the built-in 0.55/0.35 band applies. See `docs/decision_policy.md`.

## 6. Checks to reproduce

Exact commands and the results observed on 2026-10-16 are in the PROGRESS.md entry of that date. In short:

```bash
.venv/Scripts/python -m pytest -q -p no:cacheprovider        # full suite, prints skip reasons
.venv/Scripts/python tools/check_repo_hygiene.py              # nothing large/private/secret committable
pip-audit -r requirements-lock.txt --no-deps --disable-pip    # in any venv with pip-audit installed
docker compose config --quiet                                 # compose file is valid
```

Evaluation reproduction (needs the dataset; hours on CPU) is described in `docs/evaluation_guide.md` and `docs/robustness_testing.md`.
