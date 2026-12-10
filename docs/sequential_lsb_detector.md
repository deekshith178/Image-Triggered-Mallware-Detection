# Sequential (prefix) LSB detectors

Code: `app/classical/sequential_lsb.py`. Evaluation adapters: `sequential_chi_square` and
`prefix_lsb_text` in `app/evaluation/detectors.py`. Tests: `tests/test_sequential_lsb.py`.
Per-family CI tool: `tools/per_family_ci.py`. Measured results: section 6 and
`reports/evaluation_full/sequential_lsb_*`.

Neither detector is part of the ensemble. Fusion weights and thresholds are unchanged.

## 1. Why

The whole-image classical detectors (chi-square, RS, SPA) detect 0% of the ethereum,
url_ip and powershell families (full test split, 2026-10-15). Those payloads change about
140 (ethereum/url_ip) to about 900 (powershell, median) LSBs out of 786,432, all at the start
of the image. A statistic averaged over the whole image cannot see them. A detector that
reads the start of the raster-order LSB stream can.

## 2. What the dataset's embedding looks like (measured on validation images)

- **Order:** LSB replacement written sequentially from pixel (0, 0), in raster order. Within a
  pixel the bits go to **B, G, R** in that order. Bytes are packed MSB-first.
- **Format:** a 64-bit big-endian length (in bytes), followed by the **plaintext** payload.
  Decoded examples: `"0xaa2498…AF"\n` (ethereum, 45 bytes), `http://39.64.66.144:49824/i\n`
  (url_ip), `$IED = '[DllImport("kernel32.dll")]…` (powershell). Some js payloads begin
  with 1.8–5.5 kB of a single repeated character (`'AAAA…`). At least one html_js payload is
  UTF-16LE. In the mismatched test sets the payload is base64 text (b64) or the zip archive
  written as ASCII hex, `504b0304…` (zip). Every variant is therefore text: in 50 random
  test payloads per variant, 50/50 b64 payloads are entirely base64 characters and 50/50
  zip payloads entirely hex characters.
- **Cover property that matters:** the cached first 32 rows of all 2,000 validation covers
  show that 99.80% of covers have an all-(0,0,0) row 0. The figure is 99.55% for rows 0–15
  and 95.65% for rows 0–31. These are transparent-black RGBA pixels, so before embedding
  the cover LSB stream is all zeros where the payload goes.
- **Dataset anomaly:** `val/stego/image_06541_ps_1.png` carries a 1-byte payload (`"\n"`).
  It differs from its cover in 3 LSBs and cannot be detected by any payload statistic.

Because of the black top border, **any** statistic that notices non-zero LSBs in the top rows
separates clean from stego on this dataset. Results on this dataset therefore say little
about covers without such a border. Section 5 adds a diagnostic for that case.

## 3. The two detectors

Both decode the image to an RGB `uint8` array (`PIL ... .convert("RGB")`) and never look at
file-level properties (colour mode, alpha, PNG chunks, file size). In this dataset, clean
files are RGBA with metadata and stego files are RGB without it. A unit test checks that the
same pixels saved as RGB and as RGBA with metadata score identically.

### (a) `sequential_chi_square`: Westfeld sequential pair-of-values test (general)

For the interleaved sample stream and for each channel, the pair-of-values statistic
T = Σ (n₂ₖ − n₂ₖ₊₁)² / (n₂ₖ + n₂ₖ₊₁) is computed over pairs with at least 5 samples. It is
evaluated for growing raster-order prefixes (geometric grid, 4 per octave, from 64 samples
to the full stream). p = χ²_sf(T, df) with df = the number of pairs used. Each term is
asymptotically χ²(1) given its pair total; Westfeld's paper uses df − 1. The output is the
**largest prefix consistent with embedding**, L* = the largest prefix with p ≥ 0.05. The
score is log(1 + L*) / log(1 + N), taking the maximum over streams.

Its only assumption is that embedding is sequential from the first sample. That is the
standard sequential chi-square attack. Its null hypothesis ("pairs equally frequent") holds
when the message bits are uniform. **Plaintext ASCII payloads are not uniform** (bit 7 of
every byte is 0). Here the payload also starts with a length header that is mostly zeros. So
p does not stay near 1 over the embedded prefix, and L* underestimates the payload or is 0.

### (b) `prefix_lsb_text`: text structure of the leading LSB stream (order-aware)

**This detector uses knowledge of the embedding order (sequential LSB replacement from pixel
(0, 0), raster order) and of the payload type (text). It is not a general steganalysis
method.** It is a format-aware forensic check in the style of LSB-stream extraction tools. It
will not detect randomly scattered, adaptive or LSB-matching embedding, or compressed or
encrypted payloads in textured covers.

Method, over the first 32,768 pixels (64 rows of a 512-px image):

1. Extract the LSB bit stream for every channel order (6 interleaved permutations plus each
   single channel), both bit-packing orders and all 8 bit alignments. Channel order, bit
   order and byte alignment are searched, not assumed.
2. A byte is a **text byte** if it is printable ASCII (or TAB/LF/CR) and its 8 bits repeat
   neither the bits 24 positions earlier nor the bits one image row earlier. Flat colours,
   2/4/8-pixel dithers and row-repeated textures produce printable but periodic bytes. For
   example, a flat colour with parity (even, odd, even) yields `I$\x92` repeated.
3. For windows of K bytes (K = 16 … 12,288, with a finer grid below 128) starting at byte 0,
   4 or 8 (no header, 32-bit or 64-bit length header) or deeper in the prefix
   (512 … 8,192), the evidence is the log₁₀ generalised likelihood ratio of "text-byte
   fraction ≥ 0.7" against "uniform bytes" (null fraction 0.38). It is taken as the maximum
   over all windows. Fractions well below 0.7 score 0 however long the window.
4. Score = E / (E + 5). The detector flags when E ≥ 5, i.e. when the best window is 10⁵ times
   more likely under the text hypothesis.

Payloads (b) misses or scores weakly, measured on validation data: the 1-byte payload above. It is weak on
short payloads with repeated characters (a 30-byte URL gives E ≈ 4.2) and on UTF-16 text
(E ≈ 2.3, because every other byte is 0x00).

## 4. How the candidates were chosen (validation data only)

All design choices were made on the validation split. They used the cached first 32 rows of
all 8,000 validation images, plus centre crops of the 2,000 validation covers (section 5).
Test, test_b64 and test_zip were first used in the final `evaluate.py` runs.

Candidate comparison on the cached first 32 rows. Each cell is AUC / TPR (%) at the
validation clean maximum, i.e. 0% validation FPR:

| Statistic | ethereum | url_ip | powershell | js | html_js |
|---|---|---|---|---|---|
| (a) L*, interleaved | 0.500 / 0.0 | 0.610 / 22.0 | 0.565 / 13.0 | 0.568 / 13.7 | 0.522 / 4.4 |
| (a) L*, best single channel (G) | 0.538 / 7.5 | 0.791 / 58.2 | 0.927 / 85.3 | 0.806 / 61.2 | 0.633 / 26.6 |
| (a) max p over prefixes, interleaved (continuous) | 1.000 / 100 | 1.000 / 100 | 1.000 / 99.9 | 1.000 / 100 | 1.000 / 100 |
| (b) fraction of ones, first 128 px | 1.000 / 0.0 | 1.000 / 30.8 | 1.000 / 11.9 | 1.000 / 14.5 | 1.000 / 2.8 |
| (b) byte entropy, first 128 px | 1.000 / 93.9 | 1.000 / 70.9 | 1.000 / 99.9 | 1.000 / 94.4 | 1.000 / 99.8 |
| (b) final `prefix_lsb_text` | 1.000 / 100 | 1.000 / 100 | 1.000 / 99.9 | 1.000 / 99.9* | 1.000 / 100 |

\* The one js miss on cached rows is a payload starting with 5,489 `A` bytes. On the full
image (64 rows) it scores E = 672.

How to read this:
- **(a) as specified (L*) fails on these payloads.** It finds a prefix "consistent with
  embedding" in 0–22% of the interleaved cases. The raw p-value reaches AUC 1.0 only because
  clean covers give p ≈ 10⁻¹² or smaller in their all-zero top rows. That ranks "less
  degenerate than a flat black cover", not embedding, so it was not adopted as the score.
- **Fraction-of-ones and entropy** have AUC ≈ 1.0 but lose TPR at 0% FPR. A handful of covers
  (0.2%) have content in row 0, and these statistics only measure departure from zero LSBs.
- **(b) text test** is the only statistic with a meaningful null on textured covers, and it
  separates every family on validation data.

Iterations of (b), all on validation data:
1. Binomial printable-count test from byte 0. This was replaced after flat colours with
   mixed parity proved to read as text.
2. Added the lag-24-bit novelty rule. This lost js payloads that start with long `A` runs,
   so the prefix was raised to 64 rows and header-skipping starts were added.
3. On textured validation crops, row-repeated LSB planes and dithered flat colours scored
   E = 39.7 and 23.7. This led to the row-lag rule and the "fraction ≥ 0.7" likelihood ratio.
4. Sparse printable transition bytes in periodic regions led to measuring density over the
   whole window and to a minimum window of 16 bytes.
5. Short URLs and long `A` runs led to the finer small-window grid and the deeper window
   starts.

Both detectors are registered so that `evaluate.py` reports them side by side. **(b),
`prefix_lsb_text`, is the recommended new detector.** (a) is kept as the general baseline.

## 5. Diagnostic: covers without the black border (synthetic placement, not a dataset result)

To estimate behaviour on covers without the black top border, every validation cover was
centre-cropped to rows/columns 128–383. In 84.7% of these 256×256 crops fewer than 1% of
pixels are black. The detectors were run on:
- the clean crop, which is the null;
- the same crop with its own stego twin's real payload (64-bit header plus plaintext,
  extracted from the stego LSB stream) re-embedded sequentially from (0, 0) in B,G,R order,
  truncated to the crop capacity.

This is synthetic placement of real payloads in real covers. It is a diagnostic, not a
dataset result.

| | (b) `prefix_lsb_text` | (a) `sequential_chi_square` |
|---|---|---|
| Clean crops (n = 2,000): max score | E = 1.34 (0% with E ≥ 3) | score 0.688 (0.25% ≥ 0.5) |
| ethereum (n = 987) | AUC 1.000, TPR 100% at E ≥ 5, min E 7.4 | AUC 0.767, TPR 9.9% at score ≥ 0.5 |
| url_ip (n = 10) | AUC 1.000, 100%, min E 8.5 | AUC 0.996, 0.0% |
| powershell (n = 115) | AUC 1.000, 100%, min E 31.1 | AUC 0.986, 95.7% |
| js (n = 334) | AUC 1.000, 100%, min E 12.0 | AUC 0.919, 76.3% |
| html_js (n = 554) | AUC 1.000, 99.6% (UTF-16 cases lower) | AUC 0.980, 92.8% |

The diagnostic uses the first stego twin of each cover, so the family counts are uneven.
(a) also reaches the maximum score on a uniform-noise image (score 1.0): its known
false-positive mode on covers whose LSB plane is already uniform.

## 6. Measured results on the dataset

The `evaluate.py` runs used thresholds frozen on the full validation split (8,000 images)
at a 0% FPR target, then scored each full 8,000-image split. The frozen thresholds are
`prefix_lsb_text` score ≥ 0.19 (E ≥ 1.17) and `sequential_chi_square` score ≥ 0.49. Both
met the target. Full per-family tables with CIs for val (in-sample), test, test_b64 and
test_zip are in [reports/evaluation_full/sequential_lsb_summary.md](../reports/evaluation_full/sequential_lsb_summary.md).

Plain test split. Each cell is TPR % [95% Wilson CI] / ROC-AUC. All three detectors flag
0 of 2,000 clean images (FPR 0.0%, 95% CI 0.0–0.2):

| Family (n stego) | `prefix_lsb_text` | `sequential_chi_square` | `rs_analysis` (earlier run) |
|---|---|---|---|
| ethereum (1,247) | 100.0 [99.7–100.0] / 1.000 | 0.1 [0.0–0.5] / 0.654 | 0.0 [0.0–0.3] / 0.500 |
| url_ip (1,234) | 100.0 [99.7–100.0] / 1.000 | 0.2 [0.1–0.7] / 0.941 | 0.0 [0.0–0.3] / 0.500 |
| powershell (1,164) | 100.0 [99.7–100.0] / 1.000 | 50.0 [47.1–52.9] / 0.999 | 0.0 [0.0–0.3] / 0.500 |
| js (1,188) | 100.0 [99.7–100.0] / 1.000 | 44.0 [41.2–46.9] / 0.899 | 35.6 [32.9–38.4] / 0.678 |
| html_js (1,167) | 100.0 [99.7–100.0] / 1.000 | 59.1 [56.3–61.9] / 0.977 | 47.9 [45.0–50.8] / 0.741 |
| all stego (6,000) | 100.0 [99.9–100.0] / 1.000 | 30.0 [28.8–31.2] / 0.891 | 16.4 [15.5–17.3] / 0.582 |

On test_b64 and test_zip, `prefix_lsb_text` detects 100.0% [99.7–100.0] of every family
with 0/2,000 FPR and AUC 1.000. For `sequential_chi_square` the overall TPR is 42.5% (b64)
and 0.1% (zip); for RS it is 25.0% and 9.8%.

Context for these numbers:
- **The "zip" variant is hex text.** Its payload is the zip archive written as ASCII hex
  (`504b0304…`, with a newline every 32 characters). test_zip therefore does not test
  binary payloads; base64 is text as well. The evidence on binary payloads is the
  random-bytes unit test and section 5: (b) does not detect them in textured covers.
- **The validation-frozen threshold is very low** (E ≥ 1.17), because almost every
  validation cover has a black top border. At the built-in default (E ≥ 5, motivated by
  section 5), plain test misses 1 html_js (minimum E 4.18) and 1 url_ip (minimum E 4.89).
  b64 and zip stay at 100%, and the FPR stays 0/2,000. The clean maximum on every test
  split is E = 0.94.
- **Validation in-sample:** 5,999 of 6,000 stego detected. The miss is the 1-byte payload in
  section 2.
- **Latency:** `prefix_lsb_text` 66.6 ms and `sequential_chi_square` 22.5 ms per image (mean,
  with four runs sharing the CPU, so upper bounds).

## 7. Limitations

- Both detectors assume embedding starts at pixel (0, 0). Cropping, padding, rotation,
  resizing or any re-encoding that changes pixel values or shifts the origin defeats them.
  Lossless re-saving that keeps pixels unchanged does not.
- (b) detects **text** payloads, including base64 and hex text. Compressed or encrypted raw
  binary payloads in textured covers look like LSB noise and are not detected (unit test
  `test_random_binary_payload_on_textured_cover_is_not_detected`). None of the dataset's
  variants contain raw binary payloads.
- (b) is weak on very short payloads with repeated characters (around 30 bytes) and on
  UTF-16 text. A UTF-16-aware variant is a possible extension.
- (a) is not usable as a detector for plaintext payloads. Its "largest consistent prefix" is
  0 or underestimated, and it fires on covers with uniform LSB planes.
- The dataset's covers have transparent-black top rows. Near-perfect numbers here reflect
  that as much as the detectors.

## 8. Reproduce

```bash
.venv/Scripts/python -m pytest tests/test_sequential_lsb.py -q
.venv/Scripts/python -u evaluate.py --val_manifest data/processed/manifest_val.csv --manifest data/processed/manifest_test.csv --detectors sequential_chi_square,prefix_lsb_text --threshold_strategy target_fpr --target_fpr 0.0 --calibrate --compute_ci --uncertainty_margin 0.05 --seed 42 --output_dir reports/evaluation_full/sequential_lsb_test
.venv/Scripts/python tools/per_family_ci.py reports/evaluation_full/sequential_lsb_test --out reports/evaluation_full/sequential_lsb_test/per_family_ci
```
