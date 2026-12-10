# Robustness testing

Code: `app/robustness/` (transforms, payload checks, pipeline, report), CLI
`evaluate_robustness.py`. Tests: `tests/test_robustness.py`, `tests/test_input_validation.py`.
Supported inputs per detector: `docs/supported_inputs.md`.

## 1. What it does

1. Samples whole **cover groups** (one clean cover + every stego file made from it) from the
   held-out `manifest_test.csv`, deterministically by `--seed`.
2. **Guards.** Refuses to run if any sampled `cover_id` appears in `manifest_train.csv` or
   `manifest_val.csv`, if the evaluation manifest is one of those, or if `--output_dir`
   resolves (junctions included) inside the dataset root.
3. Hashes every source image, **byte-copies** it to `<output>/copies/original/`, verifies the
   copy hash. Every transform reads the copy, never `dataset/`. After the run all sources are
   re-hashed (sha256 + mtime); any change aborts the run.
4. Applies each transform, decodes the result, and records pixel identity and LSB-plane
   change for every image, plus **payload integrity** for every stego copy (§3).
5. Scores each copy with each detector, using thresholds **frozen on validation data**
   (`reports/evaluation_full/*/frozen_thresholds.json`, hashes recorded). Thresholds are not
   re-tuned per transform.
6. Aggregates per transform × detector, pooled and **per payload family**: nominal AUC,
   payload-verified AUC, FPR on clean covers, TPR on valid positives, flag rate on
   corrupted/destroyed copies, score shifts, prediction flips, and paired bootstrap 95% CIs
   (over cover groups) for ΔAUC vs the untouched copies of the same images.
7. Writes `robustness_report.md`, `robustness_dashboard.html` (static, no scripts),
   `robustness_results.json` (all parameters, dataset ids, thresholds, checkpoint hash/metadata,
   code sha256, library versions), `per_image.csv` (source and output sha256 per row) and
   `transformed_manifest.csv` (`split=test`, source `cover_id`).

Transformed copies are deleted after scoring unless `--keep_transformed` (their sha256 stays in
`per_image.csv`; every transform is deterministic, see `test_transforms_are_deterministic`).
They inherit the test split and must never be added to a training manifest.

```bash
.venv/Scripts/python evaluate_robustness.py --n_covers 200 --seed 42 --workers 8 --output_dir reports/robustness/classical_test_200
```

```bash
.venv/Scripts/python evaluate_robustness.py --report_only --output_dir reports/robustness/classical_test_200
```

```bash
.venv/Scripts/python evaluate_robustness.py --detectors srnet --n_covers 200 --workers 3 --output_dir reports/robustness/srnet_run2_test_200
```

## 2. Transform matrix (design)

**Class symmetry.** Covers are RGBA + text/dpi chunks and stego files are RGB without chunks,
so the same Pillow call is not the same treatment: resampling RGBA premultiplies alpha and
changed 2.7–3.0% of a real cover's pixels (up to 255 levels) relative to resampling its RGB
decode. Therefore **pixel transforms** (resize, crop, colour, JPEG) start from
`convert('RGB')` for both classes and save without metadata using identical encoder settings
(`tests/test_robustness.py::test_pixel_transforms_treat_rgba_covers_and_rgb_stego_identically`).
**Container transforms** (PNG recompression, metadata strip/inject; `container_normalize`
removes the difference) keep the source container on purpose: they only show that detector
scores do not depend on it. Their results are invariance checks, not robustness evidence,
and file-level features (size, chunks, mode) are never used as a detector.

The first measured run (2026-10-15, `*_v1_rgba_confound/`) resampled RGBA covers directly; its
`resize_bilinear_half` / `resize_lanczos_0p9` clean-cover numbers were confounded and are
superseded by the re-run below.

| Transform | Family | Domain | Parameters | Expected payload effect |
|---|---|---|---|---|
| `original_copy` | identity | PNG | byte copy | preserved (baseline) |
| `png_recompress_l0` / `_l9` | recompression | PNG | zlib level 0 / 9 | preserved |
| `metadata_strip` | metadata | PNG | no text/dpi chunks | preserved |
| `metadata_inject` | metadata | PNG | + tEXt Comment, iTXt Description, dpi 300 | preserved |
| `container_normalize` | metadata | PNG | → RGB, no metadata (removes the dataset's RGBA-cover/RGB-stego difference) | preserved |
| `color_rgba` | color | PNG | → RGBA, opaque alpha | preserved |
| `color_grayscale` | color | PNG | → L (ITU-R 601-2) | corrupted/destroyed |
| `color_gray_to_rgb` | color | PNG | → L → RGB | corrupted/destroyed |
| `color_ycbcr_roundtrip` | color | PNG | RGB → YCbCr → RGB | corrupted |
| `color_palette256` | color | PNG | median-cut 256 colours, no dither | preserved if ≤ 256 colours, else corrupted |
| `resize_nearest_x2` | resize | PNG | ×2, NEAREST | altered-intact (bits duplicated) |
| `resize_bilinear_half` | resize | PNG | ×0.5, BILINEAR | corrupted/destroyed |
| `resize_lanczos_0p9` | resize | PNG | ×0.9, LANCZOS | corrupted |
| `crop_bottom_64` | crop | PNG | drop bottom 64 rows | preserved unless payload reaches row 448 |
| `crop_right_64` | crop | PNG | drop right 64 columns | preserved if payload < 448 px, else altered-intact |
| `crop_topleft_8` | crop | PNG | drop top 8 rows, left 8 columns | altered-intact (large payloads) or destroyed (row-0 payloads) |
| `crop_center_half` | crop | PNG | centre ½ × ½ | mostly destroyed |
| `jpeg_q95_444`, `jpeg_q95_420`, `jpeg_q75_420` | jpeg_recompression | **JPEG** | baseline JPEG, alpha dropped | corrupted/destroyed |

## 3. Payload integrity

The dataset embeds sequentially into RGB LSBs from sample 0, so the payload region is the
prefix up to the last cover/stego LSB difference; the message is the stego LSBs over that
prefix. For each transformed stego copy (`app/robustness/payload.py`):

| Status | Rule | Valid positive? |
|---|---|---|
| `preserved` | sequential read of the copy's own raster order returns the message bit-exactly | yes |
| `altered_intact` | not sequentially extractable, but BER ≤ 1% at the transform's corresponding positions (displaced, duplicated, truncated) | yes |
| `altered_corrupted` | BER > 1% but significantly below 0.5 (one-sided binomial, p < 0.01): residual correlation | **no** |
| `destroyed` | no payload position survives, or bits indistinguishable from chance | **no** |
| `unverified` / `empty` | pair differs above bit 0 / stego LSBs equal cover | no |

Payload-verified metrics use clean covers vs valid positives only. Nominal metrics (original
labels) are also reported but are not detection metrics where payloads are gone.

## 4. Weakness rules (`app/robustness/report.py`)

Verdicts are issued only for **assessable** detector × family pairs: original-copy AUC ≥ 0.6,
and for SRNet a checkpoint whose recorded validation AUC is ≥ 0.6.

* **Container dependence** — decoded pixels identical for every image, but scores changed.
* **Detection lost while payload is present** — ≥ 50% valid positives and the payload-verified
  ΔAUC 95% CI lies entirely below 0.
* **False alarms from transformation artifacts** — clean FPR +≥ 5 points at the frozen
  threshold with ≥ 5 newly flagged covers (any detector; FPR is operationally real).
* **Flags copies whose payload was destroyed** — ≥ 50% of ≥ 5 chance-level copies flagged.
  Flagging `altered_corrupted` copies is listed as an *observation* (residual embedding).
* Payload-invalidating transforms are listed separately; lost detection there is expected.

## 5. Measured results — 2026-10-15

Run `reports/robustness/classical_test_200/` (gitignored with the rest of `reports/`; re-run
after the class-symmetry fix): 200 cover groups from `manifest_test.csv` (sha256 `44655c35…`),
800 images (200 clean / 600 stego: url_ip 127, js 126, ethereum 121, powershell 115, html_js
111), seed 42, 22 transforms, 500 bootstrap resamples, 1832.5 s on 8 CPU workers.
Versus the confounded first run (`classical_test_200_v1_rgba_confound/`): stego copies are
byte-identical; clean copies of every pixel transform changed (now RGB, no chunks), but the
only score changes were SPA on 8 bilinear-½ and 3 Lanczos-0.9 covers (SPA clean FPR 5.0 → 3.5%
and 3.5 → 3.0%). Chi-square/RS scores, payload statuses and all findings below are unchanged. Split isolation vs train/val: 0 overlapping
covers. 800/800 originals byte-identical and mtime-unchanged after the run. 0 detector errors.

**Baseline signal (original-copy AUC):** chi-square 0.497 (scores saturated), SPA 0.492, RS
0.583 pooled — but RS is 0.766 on html_js and 0.659 on js, 0.500 on ethereum, powershell and
url_ip. Only RS × {html_js, js} is assessable.

**Payload integrity (600 stego copies per transform):** preserved by all lossless PNG
re-encodes, metadata strip/inject, container normalisation and RGBA conversion (600/600).
Grayscale (591 corrupted / 9 destroyed), YCbCr round trip (599/1), bilinear ½ (555/45),
Lanczos 0.9 (600 corrupted, mean BER 0.091) and all three JPEG settings (553–564 corrupted,
36–47 destroyed, BER ≈ 0.43) invalidate it. Nearest ×2 keeps every bit (600 altered-intact).
`crop_topleft_8` destroys 293 payloads (all 121 ethereum and 127 url_ip, which live in row 0,
43 of 115 powershell, 1 html_js, 1 js) and keeps 307 intact; `crop_center_half`
destroys 444. Palette-256: 262 preserved, 152 altered-intact, 186 corrupted.

**Measured weaknesses:**

| Detector / family | Transform | Evidence |
|---|---|---|
| RS / html_js | `resize_nearest_x2` | payload intact in 111/111; AUC 0.766 → 0.500 (Δ CI [−0.317, −0.215]); TPR 52.2% → 0.0% |
| RS / js | `resize_nearest_x2` | payload intact in 126/126; AUC 0.659 → 0.500 (Δ CI [−0.204, −0.117]); TPR 31.8% → 0.0% |
| RS / all (clean covers) | `crop_center_half` | clean FPR 0.0% → 31.0% (62 of 200 covers newly flagged) at the val-frozen threshold 0.005 |

**Container invariance checks (not robustness evidence):** for chi-square, RS and SPA, `png_recompress_l0/l9`,
`metadata_strip`, `metadata_inject`, `container_normalize` and `color_rgba` leave decoded
pixels identical and every score identical. The shipped classical detectors therefore do not
exploit the dataset's RGBA/metadata container leak.

**Other measured behaviour (RS, payload-verified AUC):** cropping that keeps the payload raises
detection because RS estimates an embedding *rate* over a smaller area: `crop_bottom_64`
html_js 0.766 → 0.919 (CI [+0.106, +0.203]), js 0.659 → 0.718; `crop_right_64` html_js → 0.860.
RS still flags 53–64% of Lanczos-0.9 / palette copies whose payload is corrupted but not gone.

**JPEG copies (separate):** every JPEG copy is payload-invalid, so these are effectively clean
JPEGs. At PNG-val-frozen thresholds: chi-square flags 100% of clean-cover JPEGs (as on PNG),
RS 0% (and 0–3.8% of the stego-derived copies), SPA 2.0–8.0%. `dct_histogram` returned p = 0.0 for all 2,400 JPEG copies (constant
output), which says nothing about JPEG steganalysis. No JPEG-domain stego exists, so no JPEG
detection rate can be reported.

**SRNet (run1, not assessable):** `reports/robustness/srnet_run1_test_25_v1_rgba_confound/`
(first run, before the class-symmetry fix; a re-run was stopped by request because run1 is
not assessable — the RGBA resampling confound only touched clean copies of the two resize
transforms and does not change this conclusion), 25 cover groups
(100 images), checkpoint sha256 `5b91b2f420fa001eaceb48657f7a126df2cdabd05b00bc6053342a30fa41fbb2`
(identical before and after the run). Every image scores ≈ 0.5126; clean and stego means are
identical, FPR = TPR = 100% at the 0.5 rule, pooled AUC 0.500. The only supported statement is
that its scores are unchanged under the six pixel-preserving transforms. Re-run with run2.

### Implemented vs validated

* Implemented and tested (synthetic fixtures): transforms, payload classification, guards,
  provenance, metrics, report, report rebuild, API/adapter validation.
* Measured on real held-out data: the 200-cover classical run above (one seed, one sample).
* Not validated: any SRNet robustness (collapsed checkpoint), any JPEG-domain detection,
  adaptive embedding (WOW/S-UNIWARD/HILL), other image sizes or sources.

### SRNet run2 — 2026-10-15 (assessable)

`reports/robustness/srnet_run2_test_200/`: same 200 cover groups / 800 images as the classical
run, checkpoint sha256 `e10dbbaa…` (epoch 4, val AUC 0.742), val-frozen threshold 0.81, scored
on a GTX 1650 from `.venv-gpu` (CUDA vs CPU tile scores agree to ±0.0001), 3,655 s.

| Family | Original AUC (TPR) | Biggest measured change (payload still present) |
|---|---|---|
| html_js | 0.992 (99.1%) | `crop_center_half`: 1.0 → 0.49, TPR 7.3% (payload intact in 110/111) |
| js | 0.962 (90.5%) | `crop_topleft_8`: 0.968 → 0.928 (CI [−0.068, −0.017]) |
| powershell | 0.766 (8.7%) | `crop_topleft_8`: 0.909 → 0.480 (CI [−0.489, −0.380]) |
| ethereum / url_ip | 0.52 / 0.52 | not assessable (chance) |

* **Location dependence:** the model detects payloads at the image origin (it was trained on
  top-left crops) and misses the same embedded bits once they are moved away from it.
* **Nearest ×2 upscale:** clean FPR 0.5% → 28.5% at the frozen threshold (RS instead drops to
  chance). Robust: bottom/right crops, palette quantisation of ≤ 256-colour images.
* Container invariance holds (identical scores), as for the classical detectors.
* JPEG copies: clean FPR 0.5–1.0%; 7.7–38% of payload-invalid copies flagged (not JPEG steganalysis).
