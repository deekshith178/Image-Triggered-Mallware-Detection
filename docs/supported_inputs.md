# Supported inputs and preprocessing, per detector

Status 2026-10-15 (upload limits updated 2026-10-16). This states what each detector *accepts* (code paths read in
`app/`) and, separately, what has been *validated* on data. Accepting an input is not
evidence that the detector works on it.

## 1. The only validated domain

| Property | Dataset (`data/processed/manifest_*.csv`, `dataset/{split}/{split}/…`) |
|---|---|
| Container | PNG, 512×512, 100% of train/val/test/test_b64/test_zip |
| Covers (label 0) | **RGBA** with partial transparency (alpha = 0 on ~30% of pixels) and text/dpi metadata (`Software: www.inkscape.org`, dpi 768) |
| Stego (label 1) | **RGB**, no metadata; equal to `cover.convert('RGB')` except bit 0 (496/500 pairs in the dataset suitability audit, 800/800 in the robustness sample; pairs that differ above bit 0 are marked `unverified` and never counted as positives) |
| Embedding | LSB replacement, RGB-interleaved, row-major from sample 0 (R of pixel (0,0), G, B, then pixel (0,1), …). Changed LSBs (audit): ethereum/url_ip ~140, all within the first ~100 pixels of row 0; powershell ~900 (rows 0–14); js/html_js 5k–335k. Any crop that drops row 0 removes the small payloads entirely |
| Families | js, html_js, powershell, ethereum, url_ip (plain; b64/zip variants only in test_b64/test_zip) |

**Container leak (measured 2026-10-15, all 32,000 rows of train/val/test):** every clean file
is RGBA + metadata (every sampled cover has alpha = 0 pixels) and every stego file is RGB
without metadata. Sizes differ too: per pair, stego/cover size ratio median 1.49, range
0.70–24.7 on the 200-cover robustness sample (the audit reports 1.1–3.5× on its sample). Any detector that looks at mode, alpha, metadata or file size can reach perfect
accuracy without seeing the payload. The shipped detectors decode to RGB/luma first, and the
robustness run checks that they are unaffected (`metadata_strip`, `container_normalize`,
`color_rgba`, see `docs/robustness_testing.md`). Any future learned detector must be trained
and tested on container-normalised inputs.

## 2. API `POST /analyze` (`app/main.py` → `app/image_validation.py`)

| Check | Accepted | Rejected (status) |
|---|---|---|
| Request | `image/*` content type **or** `.png .jpg .jpeg .bmp .pgm` filename | neither (400); empty body (400); declared `text/html`, `image/svg+xml`, JavaScript or PDF type (415, 2026-10-16); file name > 1,024 chars or with NUL (400) |
| Upload size (2026-10-16) | ≤ 20 MB (`MAX_UPLOAD_BYTES`; `STEGOSHIELD_MAX_UPLOAD_MB`, 1-200, since 2026-10-16) | larger (413), from `Content-Length` before parsing, while streaming a chunked body, or after reading limit + 1 bytes |
| Decoded format (Pillow `Image.format`; extension never trusted) | PNG, JPEG, BMP, PPM/PGM | GIF, TIFF, WebP, ICO, … (415). MPO (multi-picture JPEG) is rejected too |
| Colour mode | L, LA, RGB, RGBA, P, PA, CMYK/YCbCr (JPEG) | `1` (bilevel), `I;16*` (16-bit), `I`, `F` (415) — these used to be clamped to 0/255 and returned a meaningless CLEAN |
| Size | 1×1 … 4096×4096 (`MAX_PIXELS` = 16,777,216) | larger (413), incl. Pillow decompression-bomb sizes |
| Integrity | full decode succeeds | random bytes, bad headers, truncated PNG/JPEG (400) |

The same checks apply to `POST /report`. Report download, retention and file-name handling:
`docs/analysis_reports.md`.

Before 2026-10-15 GIF/TIFF/WebP were analysed and 16-bit/bilevel images were silently
clamped. JPEG routing in the API uses the decoded format, so a JPEG named `.png` is treated as
JPEG and vice versa.

## 3. Per-detector support

| Detector | Input it reads | Conversion applied | Dimensions | Validated on |
|---|---|---|---|---|
| Chi-square (`app/classical/chi_square.py`) | 2-D uint8 | path → `convert('L')` (ITU-R 601-2 luma); ensemble/adapters pass luma | any; < 10 px returns p = 0 | PNG test split: **no signal** (scores saturated at 1.0, AUC ≈ 0.50) |
| RS (`app/classical/rs_analysis.py`) | 2-D uint8 | luma, **plus** R, G, B separately (max estimate) in the ensemble and the evaluation adapter | width ≥ 4 (4-pixel horizontal groups), else 0 | PNG test: signal on html_js/js only (`reports/evaluation_full/`) |
| SPA (`app/classical/sample_pair.py`) | 2-D uint8 | luma only | width ≥ 2 | PNG test: chance |
| SRNet (`app/spatial_dl/predict.py`) | RGB uint8 (`in_channels` from checkpoint) | L/P → RGB (gray replicated), RGBA/LA → alpha **dropped, not composited**; /255, no normalisation | 256×256 tiles covering the image, last row/column shifted to the edge; a side < 256 is nearest-neighbour expanded (never interpolated); score = max tile P(stego). Cost grows with area | Nothing yet: `models/spatial_srnet.pt` is the collapsed run1 checkpoint (sha256 `5b91b2f420fa001eaceb48657f7a126df2cdabd05b00bc6053342a30fa41fbb2`, val AUC not recorded, outputs ≈ 0.505) |
| JPEGNet (`app/jpeg_dl/predict.py`) | luma (or RGB if a checkpoint says so) | centre crop 256 | ≥ 256 or nearest-expanded | **Never**: no checkpoint, no JPEG stego data; trainer/eval refuse non-JPEG manifests |
| DCT histogram (`app/jpeg_dl/dct_histogram.py`) | decoded luma pixels | recomputes an orthonormal float 8×8 DCT of *decoded* pixels and rounds it | multiples of 8 (remainder cropped) | **Never**. It does not read the quantised coefficients stored in the JPEG and does not divide by the quantisation table, so the JSteg pair-of-values test is applied to the wrong quantity |
| Ensemble (`app/ensemble/fusion.py`) | path, PIL image or ndarray (H,W)/(H,W,1|3|4) | everything → RGB; luma derived; JPEG branch only when the **decoded** format is JPEG (PIL input) or the **extension** is `.jpg/.jpeg` (path input) | as SRNet | Fusion weights hand-set; not evaluated end-to-end |

Consequences worth knowing:

* Luma-only detectors (chi-square, SPA) never see the embedded bits directly: L = 0.299R +
  0.587G + 0.114B mixes the three LSBs, so the payload's LSB plane is not the luma LSB plane.
  RS is the only classical detector that also looks at R, G, B.
* RGBA input is analysed as its RGB channels. Pixels under alpha = 0 count like any other.
* A grayscale input to SRNet becomes R = G = B, a distribution the model never saw in
  training; scores on grayscale are unvalidated.
* There is no resizing anywhere in the inference path (by design: interpolation destroys
  the LSB plane). Images of other sizes are tiled, not rescaled.

## 4. JPEG / DCT domain: not implemented as a validated detector

What exists is scaffolding: a JPEGNet architecture with no weights, a DCT-histogram routine
that works on recomputed float DCTs, and routing that marks JPEG inputs `applicable`. With no
checkpoint the JPEG branch is excluded from fusion, so **a JPEG upload is currently analysed
only by the spatial detectors on decoded pixels**, whose thresholds were chosen on PNG
validation data. Results on PNG say nothing about JPEG and vice versa.

**Update 2026-10-22: a measured, display-only JPEG detector exists** (`docs/jpeg_dctr.md`).
It uses DCTR features on the decoded luma plus logistic regression, trained on the local
NINJA set (J-MiPOD, J-UNIWARD, UERD at QF 70/80/90). On NINJA's held-out test split it reaches
AUC 0.661 and P_E 0.367. It appears in `report_only_models.jpeg_dctr` and never changes the
verdict, so JPEG uploads are still `UNCERTAIN`. Item 3(b) below is therefore done in a
display-only form. It works on decoded pixels, as DCTR is defined, so it needed no new
dependency. Items 1, 2, 3(a) and 3(c) are still open.

**Update 2026-10-26: policy abstain-v4 gives some JPEGs a verdict.** The DCTR model retrained on
ALASKA (test AUC 0.923) decides JPEGs that are grayscale, standard quality 75 and 512×512:
a score below 0.2736 gives NO STEGO DETECTED, anything higher gives UNCERTAIN. It never gives
STEGO DETECTED, because clean JPEGs from other sources crossed its STEGO line about ten times
as often as ALASKA's own. Every other JPEG is still `UNCERTAIN` (`unsupported_input`, with the
reason). Details: `docs/jpeg_dctr.md`, `docs/decision_policy.md` §11.

Proposed separate DCT-domain implementation (not started; items marked † need approval
for a new dependency or download):

1. **Coefficient access.** Read and write quantised DCT coefficients and quantisation tables
   directly (`jpeglib` or `jpegio` †). Never derive them from decoded pixels.
2. **Data.** Build JPEG covers from the existing cover pool by compressing at fixed quality
   factors (e.g. 75 and 95), keeping each cover_id in its current split. Embed in the
   coefficient domain with reference implementations of JSteg, nsF5 and J-UNIWARD (e.g. the
   `conseal` package †) at payloads in bits per non-zero AC coefficient (bpnzac). Separate
   manifests `manifest_jpeg_{train,val,test}.csv` with `qf`, `algorithm`, `bpnzac`, `cover_id`.
   Optional external benchmark: ALASKA2 † (large download).
3. **Detectors, in order.** (a) JSteg pair-of-values chi-square on the *stored* AC
   coefficients (excluding 0 and 1), as a sanity check that must reach near-perfect detection
   on JSteg; (b) DCTR or GFR features with a linear classifier/FLD ensemble; (c) a JPEG CNN
   (e.g. JPEG-SRNet) only after (a)/(b) establish the data is correct.
4. **Evaluation.** Thresholds frozen on JPEG validation data; metrics per QF × algorithm ×
   payload; never pooled with PNG metrics. Run `evaluate_robustness.py` JPEG transforms
   (re-compression at a different QF, crop misaligning the 8×8 grid) against it.
5. **Routing.** Decide the JPEG branch from the decoded format for every input type, not
   from the file extension (path inputs to `EnsembleDetector` still use the extension).
