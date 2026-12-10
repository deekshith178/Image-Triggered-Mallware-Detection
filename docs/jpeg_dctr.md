# DCTR JPEG detector

The first measured JPEG detector in StegoShield. The API shows its score next to the other
branches (`report_only_models.jpeg_dctr`); it is never fused. Since policy **abstain-v4**
(2026-10-26) its score decides JPEGs inside its validated scope (grayscale, standard quality
75, 512×512): NO STEGO DETECTED below 0.2736, otherwise UNCERTAIN, **never STEGO DETECTED**.
Every other JPEG stays `UNCERTAIN` (`unsupported_input`). See "JPEG verdict rule" below.

## JPEG verdict rule (abstain-v4, shipped 2026-10-26)

`tools/fit_jpeg_verdict.py`; evidence in `reports/jpeg_verdict/` (`scores_val.csv`,
`fit.json`, `scores_test.csv`, `final.json`, `independent_scores.csv`, `independent.json`).
Every image went through the service's own `predict_dctr` (CPU, decoded from the file).

**Rules fixed before scoring.** On the validation split only:
- STEGO line = smallest t with (1 + #clean ≥ t) / (n_clean + 1) ≤ 1%;
- no-stego line = for each method, the largest t with (1 + #stego < t) / (n + 1) ≤ 10%; the
  smallest of the three, so no method's miss rate is above 10% on validation.

**Validation** (2,703 covers + 8,109 stego; all grayscale, exact quality 75, 512 px): STEGO line
**0.9508**, no-stego line **0.2736** (set by J-UNIWARD; UERD 0.2922, nsF5 0.9592).

**Test, scored once with the frozen lines** (2,700 covers / 8,100 stego; 95% intervals from a
cover-group bootstrap):

| | ≥ 0.9508 | < 0.2736 (CLEAN) | between |
|---|---|---|---|
| Clean covers | 20 (0.74%, 0.44–1.07%) | 1,847 (68.4%) | 833 |
| All stego | 3,100 | 524 (6.5%, 5.8–7.2%) | 4,476 |
| J-UNIWARD | 319 | 281 (10.4%) | 2,100 |
| UERD | 288 | 239 (8.9%) | 2,173 |
| nsF5 | 2,493 | 4 (0.1%) | 203 |

The 1% false-alarm target held on test. J-UNIWARD's miss rate (10.4%) is just above the 10%
validation target.

**Independent clean check (report-only, after the test).** 1,200 clean images from outside
ALASKA (the COCO val2017 + DIV2K validation half, `docs/independent_clean.md`) were made into
in-scope JPEGs (centre square crop, Lanczos resize to 512, grayscale, PIL quality 75) and
scored with the frozen lines:

| | ≥ 0.9508 | < 0.2736 (CLEAN) | between |
|---|---|---|---|
| All (1,200) | **127 (10.6%)** | 697 (58.1%) | 376 |
| COCO (750) | 88 (11.7%) | 490 | 172 |
| DIV2K (450) | 39 (8.7%) | 207 | 204 |

Clean JPEGs from other sources crossed the STEGO line about 14 times as often as ALASKA's own
covers. ALASKA images come from one development pipeline, and the detector learned that
source: the known cover-source mismatch problem. So the shipped rule has
`jpeg_decides_stego: false`: a score at or above 0.9508 gives UNCERTAIN with reason
`band_only_evidence`, as abstain-v3 does for the pixel score band. The rule can still clear
images: 58% of the independent clean JPEGs got NO STEGO DETECTED. The STEGO-capable variant is
kept for reference at `reports/jpeg_verdict/policy_abstain_v4_candidate.json`.

**What NO STEGO DETECTED on a JPEG means.** The score is below the line that 6.5% of ALASKA
stego images (10.4% of J-UNIWARD) also fall below. Stego JPEGs made with other methods, smaller
payloads or from other image sources were not measured and may score lower.

**Scope checks** (`decision.jpeg_rule.problems`): colour mode other than grayscale, a quality
other than exact IJG 75 (non-standard tables count as out of scope), a size other than
512×512, a DCTR model other than the fitted one (sha256 `6ea4490db2d5…`), or no DCTR score.
Each gives UNCERTAIN with the reason in the `unsupported_input` message.

## Current model: trained on ALASKA (installed 2026-10-24)

`models/jpeg_dctr.npz`, sha256 `6ea4490db2d5…`. It was trained in Colab with
`StegoShield_Colab_JPEG_DCTR.ipynb`; the full report is `models/jpeg_dctr_alaska_results.json`.
The data is ALASKA 512×512 grayscale quality-75 covers with J-UNIWARD, UERD and nsF5 at
0.4 bpnzAC: 6,000 train covers, all 2,703 validation and 2,700 test covers, each with its
three stego versions, split by cover.

| C (validation AUC) | 1e-4 | 1e-3 | 1e-2 | **0.1** | 1 | 10 |
|---|---|---|---|---|---|---|
| | 0.770 | 0.849 | 0.907 | **0.921** | 0.913* | 0.901* |

\* lbfgs reached max_iter. C = 0.1 converged and is not at the edge of the grid. The threshold
is 0.5334 (minimum validation P_E, 0.149).

**Test (scored once; 2,700 covers / 8,100 stego; 95% intervals from a cover-group bootstrap):**

| | AUC | P_E | FPR | TPR |
|---|---|---|---|---|
| **All methods** | **0.923** (0.918–0.928) | 0.154 (0.147–0.161) | 12.1% | 81.2% |
| J-UNIWARD | 0.885 (0.878–0.892) | 0.197 | 12.1% | 72.6% |
| UERD | 0.889 (0.882–0.896) | 0.201 | 12.1% | 71.9% |
| nsF5 | 0.995 (0.993–0.996) | 0.064 | 12.1% | 99.2% |

The majority-class baseline is 75.0% accuracy; the model reaches 82.9%, with precision 95.3%.
Validation AUC (0.921) and test AUC (0.923) agree.

**Checked locally:**
- 400 test images (100 covers + their stego) were scored through the service's own
  `predict_dctr`, which decodes each JPEG itself: AUC 0.943, FPR 11.0%, TPR 84.0%. That agrees
  within sampling noise; all images were read as quality 75, in range.
- Live `/analyze` on test cover 00054: 0.138 (not flagged); its nsF5 version 0.989 and its
  J-UNIWARD version 0.851 (flagged). All verdicts are UNCERTAIN.

**Scope:** grayscale quality-75 JPEGs. Other qualities and colour JPEGs are scored on their
decoded luma with a "not trained on" note and are unvalidated. At this threshold about 1 in 8
clean ALASKA images is flagged, so the score is a lead, not a verdict.

**The earlier NINJA-trained model** (sha256 `5c027d7c1108…`, test AUC 0.661; described in the
sections below) was overwritten in `models/` before a backup was made. It cannot be rebuilt,
because the NINJA images were removed. Its measured results remain below and in
`reports/jpeg_dctr/`.

## Retraining on many image sources (notebook prepared 2026-10-27, not run yet)

`StegoShield_Colab_JPEG_DCTR_multisource.ipynb` (builder
`tools/build_colab_jpeg_dctr_multisource_notebook.py`, smoke test
`tests/test_colab_jpeg_dctr_multisource_notebook.py`). Goal: lines that hold on clean JPEGs
from outside ALASKA, so that JPEG STEGO verdicts could be considered again.

- **Inputs** in `MyDrive/StegoShield/`: `alaska_jpeg_stego.zip`, `BOSSbase_1.01.zip`,
  `train2017.zip` (COCO), and optional zips in `extra_sources/`. A zip named `test2017` is
  refused: COCO test2017 and the user's own photos are the untouched test, used later.
- **New sources:** 2,000 seeded images per zip, converted by `app/jpeg_dl/scope_convert.py`
  (the same converter as the independent check), split 70/15/15 by image. Train covers get one
  stego version (method rotated, payload 0.1 / 0.2 / 0.4 bpnzAC); val and test covers get all
  three methods. Stego comes from `tools/generate_jpeg_stego.py`'s own `embed()` (conseal),
  and every file is read back and checked.
- **Training:** ALASKA's 6,000 train covers (feature chunks reused from Drive) plus the new
  train images; each source gets equal weight within each class; C in {1e-3, 1e-2, 0.1, 1}
  by pooled validation AUC.
- **Lines (validation only):** STEGO line = the largest per-source conformal 1% line;
  no-stego line = the smallest per-(source, method) conformal 10% line.
- **Test once** per source, method and payload. Outputs: `jpeg_dctr.npz`,
  `jpeg_dctr_multisource_results.json`, `multisource_scores.csv` and
  `multisource_eval_images.zip` (val/test images of the new sources).
- **Expected time** with 2 Colab CPUs: about 3–4 h; everything is saved in chunks to
  `MyDrive/StegoShield/dctr_multisource/`, and Run all resumes. Measured here per 512 px
  image on one core: J-UNIWARD 3.9 s, UERD 1.3 s, nsF5 < 0.01 s, DCTR 0.7 s.
- **Before STEGO verdicts come back:** an untouched check on COCO test2017 plus the user's
  photos (with stego made from them) must show false STEGO <= 1% with a Wilson 95% upper bound
  <= 2%. Until then the shipped rule stays NO STEGO DETECTED / UNCERTAIN only. Installing the
  new model also turns the current JPEG rule off by itself (`jpeg_model_sha256` no longer
  matches) until its lines are written into the policy.

**Reproducibility note (found 2026-10-27):** DCTR works in float32, so the number of BLAS
threads can move a score by up to about 0.007 (e.g. 0.2173 vs 0.2238 for one COCO image).
Single-thread runs reproduce exactly. The live server is multi-threaded, so a score within
about 0.01 of a line can fall on either side.

## ALASKA2 colour JPEGs (checked 2026-10-27; notebook prepared, not run)

The user added the Kaggle ALASKA2 data (`dataset/alaska/alaska2-image-steganalysis/`: `Cover` =
clean, `JMiPOD`, `JUNIWARD`, `UERD` = stego, 75,000 images each with identical names; `Test`
is unlabelled and unused). Checked directly on the files:

- **Format (all 75,000 covers, read 2026-10-27):** 512×512 **colour** JPEG, baseline, 4:4:4,
  standard IJG tables, **25,000 each at quality 75, 90 and 95**, no read errors. The stego files
  keep their cover's tables and size (900 of 900 sampled pairs).
- **Chroma:** 12–23% of the embedding changes are in Cb/Cr (60-cover sample: JMiPOD 12%,
  J-UNIWARD 23%, UERD 12%), so a luma-only detector sees only part of the payload.
- **Overlap with the grayscale ALASKA set:** 16,846 photo numbers exist in both, and the
  luma of a pair correlates 0.98–1.00. They are the same photos. The packager gives them the
  grayscale split and group (test stays test), so ALASKA2 cannot leak the grayscale test set.
- **What it adds:** colour and two more qualities (90, 95). It does **not** add image sources:
  it comes from the same ALASKA pipeline, so it does not fix the 10.6% false STEGO on
  COCO/DIV2K clean photos (see the multi-source notebook for that).

**Code and notebook.** `StegoShield_Colab_JPEG_DCTR_alaska2.ipynb` (builder
`tools/build_colab_jpeg_dctr_alaska2_notebook.py`) reads the Kaggle zip
(`MyDrive/StegoShield/alaska2-image-steganalysis.zip`) member by member, without unzipping: it
samples 10,000 covers, reads their quality, merges near-duplicate photos, inherits the split of
photos shared with the grayscale set (when `alaska_jpeg_stego.zip` is on Drive), splits the rest
70/15/15 by group per quality, and takes up to 2,000 / 400 / 400 covers (train / val / test) per
quality with their three stego versions. It trains one DCTR logistic model per quality (75, 90,
95), picks C and the decision lines per quality on validation, scores each quality's test split
once (per method, with intervals) and exports `jpeg_dctr_alaska2.npz` in the service's
per-quality format. The split logic is `app/jpeg_dl/alaska2_split.py`, embedded verbatim in the
notebook and shared with `tools/package_alaska2.py` (an optional local packager that writes the
same subset as a zip; not needed for Colab). `app/jpeg_dl/dctr_detector.py` gained optional
per-group thresholds (`meta.thresholds`; `predict_dctr` reports the threshold of the group it
used). Tests: `tests/test_colab_jpeg_dctr_alaska2_notebook.py`.

**Not changed:** the shipped model and policy (abstain-v4 still decides only grayscale quality-75
512 px JPEGs). A per-quality, luma-only model would still be out of scope for the rule until its
lines are fitted and validated.

## What it is

| Part | Choice |
|---|---|
| Features | DCTR (Holub & Fridrich 2015), 8,000 values, `app/jpeg_dl/dctr.py` |
| Input | decoded JPEG luma straight from libjpeg (YCbCr, no RGB round trip) and the quality from the quantisation tables |
| Crop | centred, at most 1024 × 1024 px, corner on the 8 × 8 grid |
| Classifier | L2 logistic regression, class-balanced, standardised on train (`app/jpeg_dl/dctr_detector.py`) |
| Model file | `models/jpeg_dctr.npz` (not in Git), read with `allow_pickle=False`; `STEGOSHIELD_JPEG_DCTR_MODEL` |
| Training data | NINJA (`jpeg dataset/NINJA`, local, origin and licence not recorded): 299 source images × QF 70/80/90 × cover + J-MiPOD + J-UNIWARD + UERD |

The DCTR code was checked against its defining properties (orthonormal basis, phase
alignment on grid-aligned basis patterns, normalised histograms, quality estimation), not
against the authors' reference implementation, which is not available here.

## How it was trained and evaluated

`tools/train_jpeg_dctr.py`. The rules were fixed before the run, and the test split was used
only once:

1. A source image is `<category>/<stem>`. All 12 versions of it (3 qualities × cover + 3 stego)
   stay in one split. Sources whose QF90 covers are confirmed near-duplicates (the split-hygiene
   rule: pHash ≤ 6 bits and PSNR ≥ 30 dB) are merged first. Two pairs were merged.
2. Split: 60 / 20 / 20 % by group, stratified by category, seed 42. Train 178 groups (540 covers
   / 1,620 stego), val 60 (180 / 540), test 59 (177 / 531).
3. Model choice on validation ROC-AUC: one global model or one per quality, C ∈ {1e-4 … 1}.
   Chosen: global, C = 1 (val AUC 0.675).
4. Threshold: minimum validation P_E, frozen at 0.6711.

```bash
.venv/Scripts/python tools/train_jpeg_dctr.py --workers 8
```

Outputs are in `reports/jpeg_dctr/`: `summary.md`, `summary.json`, `splits.json`,
`test_scores.csv` and `features.npz` (a cache), plus `models/jpeg_dctr.npz`.

## Results (test, measured 2026-10-22)

The majority-class baseline accuracy is 75.0% (3 stego per cover). The 95% intervals come
from a cluster bootstrap over source groups.

| Metric | Value | 95% CI |
|---|---|---|
| ROC-AUC | 0.661 | 0.635–0.691 |
| P_E | 0.367 | 0.338–0.396 |
| FPR at the frozen threshold | 27.7% (49 / 177) | 20.3–35.6% |
| TPR at the frozen threshold | 54.2% (288 / 531) | 47.1–62.0% |

| | QF70 | QF80 | QF90 |
|---|---|---|---|
| J-MiPOD AUC | 0.771 | 0.708 | 0.630 |
| J-UNIWARD AUC | 0.705 | 0.635 | 0.597 |
| UERD AUC | 0.727 | 0.636 | 0.617 |

Per method (all qualities), AUC: J-MiPOD 0.693, J-UNIWARD 0.638, UERD 0.653. Per category,
AUC: Camera 0.746, Social Media 0.679, Screenshots 0.662, Websites 0.648, WhatsApp 0.630.
Validation AUC (0.675) and test AUC (0.661) agree.

## How to read it

- The detector is weak but real: it is above chance in every setting, and its intervals
  exclude 0.5. At its threshold it misses about half of the stego images and flags about a
  quarter of the clean ones. That is why it is display-only.
- Higher quality is harder, as expected: there are fewer zero coefficients to hide in and
  smaller quantisation steps.
- C = 1 was the largest value in the pre-set grid, and validation AUC was still rising there.
  A wider grid could do slightly better. Choosing it now would happen after the test results
  were seen, so it is left for a new pre-registered run.
- Feature time in the training run was 3.6 s median per JPEG with 8 processes competing. Alone,
  a full-size 16 MP photo took 0.2 s to decode and 1.35 s for DCTR.

## Limitations

- 299 source images: wide intervals, and the result is specific to NINJA's sources, the three
  methods and its (unstated) payload. Measured luma change rates are 7–11% of non-zero coefficients.
- Trained on standard IJG tables at QF 70/80/90. Other qualities or non-standard tables are
  scored with a note (`quality_in_training_range: false`) and are unvalidated.
- Only luma is analysed. Whether NINJA's stego images also change chroma was not checked:
  no JPEG-coefficient library is installed.
- Scores are logistic outputs under the training class mix, not calibrated probabilities.

## Retraining on ALASKA in Colab (prepared 2026-10-23)

The NINJA data behind the model above was removed from this machine, and the first JPEG CNN
run on ALASKA failed (JPEGNet stayed at AUC 0.50). A diagnostics run in Colab
(`StegoShield_Colab_JPEG_diagnostics.ipynb`) showed the ALASKA data is learnable with DCTR:
validation AUC 0.82 for J-UNIWARD and UERD and 0.999 for nsF5, from only 600 training pairs.

`StegoShield_Colab_JPEG_DCTR.ipynb` (builder `tools/build_colab_jpeg_dctr_notebook.py`)
retrains this detector on ALASKA using Colab's CPUs. It embeds `dctr.py` and
`dctr_detector.py` verbatim, so the export is in the service's own format. Rules fixed
before running:

- 6,000 seeded train covers, plus all 2,703 validation and 2,700 test covers, each with its
  three stego versions.
- Features are saved to Drive in chunks, so the run can be resumed.
- C in {1e-4, 1e-3, 1e-2, 0.1, 1, 10}, chosen on validation AUC; if the choice is at the
  edge of the grid, the report says so.
- Threshold = minimum validation P_E, frozen.
- The test split is scored once: per method, with cover-group bootstrap intervals.

The export, `jpeg_dctr.npz`, covers grayscale quality-75 JPEGs and stays display-only. When
it is installed, the NINJA model is kept as `models/jpeg_dctr_ninja.npz`.
