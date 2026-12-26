# JPEG CNN detector (EfficientNet-B0 on ALASKA2)

Status 2026-10-27: **code, notebook and installer ready and tested on tiny data; not trained
yet.** Until `models/jpeg_cnn.pt` is installed with `tools/install_jpeg_cnn.py`, nothing changes:
colour JPEGs stay UNCERTAIN and grayscale quality-75 JPEGs are handled by the DCTR rule
(`docs/jpeg_dctr.md`).

## Why a CNN

The DCTR + logistic model separates clean from stego JPEGs only partly (ALASKA test AUC 0.923;
J-UNIWARD 0.885, UERD 0.889), reads only the luma plane and covers grayscale quality 75. The
ALASKA2 competition was won by ImageNet-pretrained EfficientNets on decoded colour pixels.
EfficientNet-B0 is the smallest of them and trains on one Colab T4.

## Pieces

| Piece | File |
|---|---|
| Detector (load, score, scope facts) | `app/jpeg_dl/cnn_detector.py` |
| Training notebook (Colab or Kaggle GPU) | `StegoShield_Colab_JPEG_CNN_alaska2.ipynb`, builder `tools/build_colab_jpeg_cnn_alaska2_notebook.py` |
| Installer (verify + policy rule) | `tools/install_jpeg_cnn.py` |
| Policy | `jpeg_rules` in `app/ensemble/decision_policy.py` ("abstain-v5"), next to the DCTR rule |
| Service | `report_only_models.jpeg_cnn`, `/health` `models.jpeg_cnn` and `decision_policy.jpeg_rule.rules`, `/ready`, report inventory and threshold row, dashboard row "JPEG detector (CNN)" |
| Tests | `tests/test_jpeg_cnn_detector.py`, `tests/test_colab_jpeg_cnn_alaska2_notebook.py` |

## What the model sees

The decoded 512 × 512 RGB pixels of the JPEG (Pillow / libjpeg), ImageNet-normalised. Four
classes: cover, JMiPOD, JUNIWARD, UERD. Stego score = 1 − P(cover), rounded to 4 decimals. Images
that are not 512 × 512 are refused instead of resized (resampling erases the signal).

## Rules (fixed before training; in the builder's docstring)

- **Splits:** `app/jpeg_dl/alaska2_split.py`: near-duplicate photos merged; photos also in the
  grayscale ALASKA set keep that split (its test photos never train this model); the rest
  70/15/15 by group per quality. All train covers are used; validation and test are 1,000
  covers per quality, each with its three stego versions.
- **Training:** pretrained EfficientNet-B0, flips and 90° turns, AdamW (5e-4, weight decay
  1e-2), one-cycle schedule, mixed precision, batch 32, up to 10 epochs, early stop after 3
  epochs without a better validation AUC; the best epoch is kept.
- **Clean photos from other sources:** every zip in `MyDrive/StegoShield/independent_clean/`
  (e.g. COCO val2017, DIV2K valid), up to 3,000 photos each, split 50/50 by photo into a
  calibration half and a check half, converted to 512 px 4:4:4 colour JPEG at each quality
  (`app/jpeg_dl/scope_convert.to_colour_jpeg`). Zips with stego folders are refused.
- **Lines per quality (validation and calibration only):** no-stego line = smallest
  per-method conformal 10% miss line; STEGO line = the larger of the conformal 1% clean line on
  ALASKA2 validation covers and on the independent calibration half.
- **Test once, then the STEGO gate:** a quality may report STEGO DETECTED only if, at its STEGO
  line, the ALASKA2 test covers **and** the independent check half each have ≤ 1% clean images
  above it with a Wilson 95% upper bound ≤ 2%. Otherwise that quality says only NO STEGO
  DETECTED or UNCERTAIN, with reason `band_only_evidence`.

## Training on Kaggle

The same notebook runs on Kaggle (free GPU quota per week, sessions up to 12 h). There, ALASKA2 is
attached as the competition's own data, so nothing has to be uploaded. The notebook finds its
inputs under `/kaggle/input` by name:

| Input | How to attach | Found by |
|---|---|---|
| ALASKA2 (required) | Add Input → Competitions → "ALASKA2 Image Steganalysis" | a folder holding `Cover/`, `JMiPOD/`, `JUNIWARD/`, `UERD/` |
| Grayscale splits (optional) | upload `data/raw/alaska_qf75_gray512/splits.csv` as a private dataset | a `splits.csv` with the grayscale header whose rows start `covers/` |
| Clean photos from other sources (needed for STEGO verdicts) | upload `val2017.zip` and `DIV2K_valid_HR.zip` as a private dataset, or add public COCO 2017 / DIV2K datasets | inputs named `val2017` or `DIV2K_valid_HR` (folder or zip), or a folder `independent_clean/`; COCO `train2017` is ignored |
| Earlier run to resume (only after a stop) | Add Input → the notebook's own earlier version output | a folder `jpeg_cnn_alaska2/` holding `last.pt` |

Settings: Accelerator = GPU (T4 x2 or P100; one GPU is used), Internet = on (the ImageNet
starting weights are downloaded; needs a phone-verified account). Outputs are written to
`/kaggle/working/jpeg_cnn_alaska2/`. Run it with *Save Version → Save & Run All*, so it keeps
running with the browser closed. Download `jpeg_cnn.pt` and `jpeg_cnn_alaska2_results.json` from
the version's Output.

## v1 result (Kaggle, 2026-10-28)

Best epoch 9 of 10 (validation AUC 0.790). Test AUC 0.843 / 0.803 / 0.701 at QF 75 / 90 / 95.
The STEGO gate failed narrowly at every quality: QF75 ALASKA2 test covers 1.2% above the STEGO
line (12/1000); QF90 and QF95 clean photos from other sources 1.48% and 1.61%. Installed, it
would be a NO STEGO / UNCERTAIN detector only. At the no-stego line, J-UNIWARD is missed 9.8 /
9.5 / **13.1%** (QF95 above the 10% target). The decoder check on the PC matched exactly
(24 reference images, difference 0.0). Files: `downloads/jpeg_cnn_alaska2/` (not in git).

## v2 recipe (`StegoShield_Kaggle_JPEG_CNN_alaska2_v2.ipynb`)

Builder `tools/build_kaggle_jpeg_cnn_v2_notebook.py`; it reuses v1's input discovery, splits,
lines, test and gate, and changes:

| | v1 | v2 |
|---|---|---|
| first convolution | stride 2 (image halved at once) | **stride 1** (full resolution; about 4x the compute) |
| start | ImageNet | **the v1 weights** when a v1 `jpeg_cnn.pt` is attached, else ImageNet |
| length | 10 epochs | 6 from v1 (12 from ImageNet), early stop after 5 chunks without a better AUC |
| scoring | one view | **4 views averaged** (0/90/180/270 degrees), in the notebook and the service |
| validation / test covers per quality | 1,000 / 1,000 | 2,000 / 2,000 |
| clean photos per outside source | 3,000 | 5,000 (all of COCO val2017) |
| sessions | one | several: chunks of 70,000 images, each saved; stops before Kaggle's 12 h and continues next session |
| GPU | one, batch 32 | largest batch that fits, accumulated to 32; both GPUs of "T4 x2" |

The checkpoint is format 2 (`options`: `stem_stride`, `tta`); format-1 (v1) files still load.
The installer and service need no other change. This is the **second** test of a JPEG CNN on the
ALASKA2 test split; the results file records it (`test_attempt`).

Running on Kaggle: upload `downloads/jpeg_cnn_alaska2/jpeg_cnn.pt` as a private dataset and add
it with the ALASKA2 competition data and the clean-photo dataset; GPU T4 x2, Internet on;
*Save & Run All*. When the log ends with "Training continues in the next session", add that
version's output as an input and *Save & Run All* again, until it says "exported jpeg_cnn.pt".
Time per chunk is printed; the GPU speed with the full-resolution stem has not been measured here.

## Installing

```
.venv/Scripts/python tools/install_jpeg_cnn.py path/to/jpeg_cnn.pt --dry_run
.venv/Scripts/python tools/install_jpeg_cnn.py path/to/jpeg_cnn.pt
```

The installer:
1. loads the file with the restricted loader;
2. checks every quality's lines;
3. re-scores the 24 reference JPEGs stored in the file. A score more than 0.01 away from the
   Colab score stops the install, because a different decoder would invalidate the lines;
4. copies the file to `models/jpeg_cnn.pt` and adds the rule to `models/decision_policy.json`.
   The rule is tied to the file's SHA-256, and the previous policy is kept as
   `decision_policy.before_jpeg_cnn.json`.

`--no_stego` installs a CLEAN-or-UNCERTAIN rule even if the gate passed.

## Scope after installing

| JPEG | Decided by |
|---|---|
| colour, 512 × 512, 4:4:4, standard quality 75 / 90 / 95 | JPEG CNN rule |
| grayscale, 512 × 512, standard quality 75 | DCTR rule (CLEAN or UNCERTAIN) |
| anything else (4:2:0 chroma, as most camera and web JPEGs; other sizes or qualities) | UNCERTAIN, with the reason |

## Limits

- No stego JPEGs from outside ALASKA2 exist here, so miss rates are known only for ALASKA2
  (JMiPOD, J-UNIWARD, UERD at its payloads). Other tools, smaller payloads and re-saved
  images are unmeasured.
- 4:2:0 chroma subsampling, which most phone, web and social-media JPEGs use, is out of scope.
  ALASKA2 has no 4:2:0 stego to train or test on.
- DCTR and CNN scores are computed in float32. Thread count and hardware move a score
  slightly, so a score within about 0.01 of a line can fall on either side.

## Original phone JPEG evaluation

`tools/evaluate_phone_jpegs.py` evaluates the deployed policy using original JPEG bytes through the analysis endpoint. Prepare a CSV with columns `path,label,device,source_id`. Paths are relative to the CSV, labels are `clean` or `stego`, and related versions of one photo share a source ID. Keep phone/device provenance and hold out source photos for the final test. Obtain clean and stego labels from known generation or provenance records.

Run `python tools/evaluate_phone_jpegs.py manifest.csv --out reports/phone_jpeg_eval.json`.

The JSON reports verdicts, errors, sampling, quality and dimensions, false STEGO, false CLEAN, detection rate and decisive coverage, grouped by device and sampling. Duplicate image bytes are rejected. It provides a local evaluation path while Linux CI is deferred. Representative phone data and a validated model are still required to expand the supported scope.
