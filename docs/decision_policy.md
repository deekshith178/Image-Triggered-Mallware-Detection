# Final-verdict decision policy and uncertainty

Since 2026-10-16, StegoShield's final verdict (`STEGO_DETECTED`, `CLEAN` shown as
"NO STEGO DETECTED", or `UNCERTAIN`) comes from an explicit, configurable decision policy:
`app/ensemble/decision_policy.py`. Every analysis returns a `decision` block saying how
the verdict was reached and, when the verdict is UNCERTAIN, why.

Measured results are in `reports/decision_policy/summary.md` (with `results.json`,
`val_grid.csv` and `test_decisions.csv`).

## 1. What the detector outputs are

None of the scores below is a calibrated probability. They are not interchangeable.

| Output | Kind | Range | Notes |
|---|---|---|---|
| `branch_results.classical` vote | rule-based consensus vote | {0, 0.5, 1} | Ordinal. Chi-square, RS and SPA flags, plus per-channel RS escalation. |
| `branch_results.spatial_dl.score` | softmax of SRNet logits, **max over 256 px tiles**, near-uniform tiles skipped (§8) | [0, 1] | Uncalibrated. The max over tiles shifts clean scores up (validation clean median 0.485, 95th percentile 0.682). Test ECE 0.093 when read as a probability. |
| `branch_results.jpeg_dl.score` | softmax | [0, 1] | No trained checkpoint; never used. |
| `branch_results.payload_structure.evidence` | text evidence E, a log10 likelihood-ratio statistic | ≥ 0 | Not a probability. `score = E / (E + 5)` is a display transform. |
| `confidence` | 0.6 · spatial + 0.4 · classical vote (hand-set weights) | [0, 1] | Heuristic decision score. Test ECE 0.32 and Brier 0.272 when read as a probability. That is worse than always predicting the validation stego rate (Brier 0.1875). |
| Platt / isotonic outputs | calibrated probabilities | [0, 1] | Offline only (`tools/evaluate_decision_policy.py`). Fitted on validation data, so they are calibrated **only for the validation class mix** (25% clean). Not used for decisions. |

Calibration was measured on the full validation and test splits (8,000 images each; maps fitted on val, scored on test):

| Score | Map | Brier (test) | ECE (test) |
|---|---|---|---|
| SRNet max-over-tiles | raw | 0.1716 | 0.093 |
| | Platt | 0.1623 | 0.057 |
| | isotonic | 0.1577 | 0.006 |
| fused `confidence` | raw | 0.2718 | 0.320 |
| | Platt | 0.1612 | 0.051 |
| | isotonic | 0.1577 | 0.006 |
| constant (val stego rate 0.75) | — | 0.1875 | — |

Isotonic calibration makes the scores well calibrated *for this class mix*, but it carries
little information: Brier only drops from 0.1875 to 0.158. The two isotonic rows agree to
5 dp although the maps differ. Both are dominated by one large group of images that no
score separates: clean, ethereum and url_ip images have the same fused-score distribution
(validation 5th / 50th / 95th percentiles 0.237 / 0.291 / 0.409 for clean; 0.238 / 0.291 / 0.409
for ethereum). A calibrated probability for that group is about 0.6 under the validation mix,
and a different value under any other prior. That is why the policy does not threshold
calibrated probabilities: monotone calibration would not change which images pass a
threshold, and the probabilities depend on the prior. It thresholds the score on
**class-conditional** rates instead.

## 2. The policy

Rules are applied in this order. Every condition found is reported, not only the first.

1. **Payload-structure rule.** If E ≥ `payload_evidence_threshold` (5.0), the verdict is
   STEGO DETECTED (`rule: payload_override`). The rule assumes sequential LSB text from
   pixel (0, 0). It is not general steganalysis, so it only ever raises the verdict.
2. **Abstention conditions** → UNCERTAIN (`rule: abstain`), each with a reason code:

   | Code | When | Blocks |
   |---|---|---|
   | `detector_unavailable` | a branch in `required_branches` (spatial_dl, classical) has no usable score: no checkpoint, it failed or it was excluded | STEGO and CLEAN |
   | `detector_unavailable` (payload_structure) | the payload check failed or returned non-finite evidence | CLEAN only (the STEGO evidence of the band still stands) |
   | `non_finite_score` | a required branch score or `confidence` is NaN, ±inf, non-numeric or outside [0, 1] | STEGO and CLEAN |
   | `unsupported_input` | JPEG input; an image smaller than `min_image_side` (256 px) in either dimension, whose tiles are nearest-enlarged (nearest ×2 raised clean FPR from 0.5% to 28.5% in the robustness run); a pixel grid showing nearest-neighbour or bilinear ×2 upscaling (upscaling score ≥ `resampling_threshold`, §7; the reason carries `"check": "resampling"`) | STEGO and CLEAN |
   | `policy_not_validated` | the policy file names a spatial checkpoint SHA-256 that differs from the loaded one | STEGO and CLEAN |

   A fired payload rule still decides STEGO DETECTED. Any conditions are then kept as
   **cautions** (`blocking: false`) and shown as such.
3. **Score band** on `confidence`: STEGO DETECTED if `confidence ≥ stego_threshold`;
   NO STEGO DETECTED if `confidence < clean_threshold`; otherwise UNCERTAIN with
   `borderline_score`.

The `decision` block in `/analyze`:

```json
"decision": {
  "policy": "abstain-v1 (val-fitted, policy fit, alpha=0.001, beta=0.05)",
  "verdict": "UNCERTAIN", "abstained": true, "rule": "abstain", "band_verdict": "CLEAN",
  "score": 0.1992, "score_kind": "heuristic decision score (not a probability)",
  "thresholds": {"stego_detected": 0.4913, "clean_below": 0.4913, "source": "fitted on validation data ..."},
  "payload_override": {"enabled": true, "evidence": 0.0, "threshold": 5.0, "fired": false},
  "reasons": [{"code": "unsupported_input", "title": "Unsupported input", "message": "...", "blocks": ["STEGO_DETECTED", "CLEAN"], "blocking": true}],
  "uncertainty_reasons": ["unsupported_input"],
  "validation": {"n_clean": 2000, "n_stego": 6000, "clean_false_alarm_rate": 0.0005, "stego_miss_rate": 0.000333, "...": "..."},
  "legacy": {"verdict": "CLEAN", "rule": "score_band", "differs": true, "thresholds": {}},
  "note": "UNCERTAIN means the policy abstains. ... not a probability that this particular result is wrong."
}
```

Other changes to the response (documented contract changes; every existing key is kept):
- `fusion.thresholds` holds the policy's band plus `source`. `"uncertain"` keeps its old
  meaning: CLEAN below it.
- `fusion.verdict` is the band verdict under those thresholds, before the payload rule
  and abstention.
- `verdict_override.from_verdict` is what the policy would have said without the payload
  rule.
- `GET /health` adds `decision_policy` (with `upscaling_check: {enabled, threshold}`).
- `decision.input_checks.resampling` = `{enabled, checked, score, pattern, threshold, flagged}`.

## 3. Thresholds: fitted on validation only

`tools/evaluate_decision_policy.py` uses `select_abstention_thresholds` in
`app/evaluation/thresholding.py`. For a false-alarm target α and a miss target β:

```
stego_threshold = smallest t with (1 + #{clean: R or s ≥ t}) / (n_clean + 1) ≤ α
clean_threshold = largest  t with (1 + #{stego: not R and s < t}) / (n_stego + 1) ≤ β
```

The +1 terms are the split-conformal correction. Assuming exchangeability with validation
images of the same class, they bound the class-conditional false-alarm and miss rates.
Being class-conditional, they do not depend on the class mix. R marks images the payload
rule already calls STEGO:

- **policy fit** (default) counts R, so α and β bound the whole policy;
- **band fit** ignores R, so they bound the score band alone.

If the thresholds cross, there is no uncertainty region. If a target is infeasible
(α < 1/(n+1)), that side of the band is disabled.

The shipped `models/decision_policy.json` is the policy fit with α = 0.001 and β = 0.05.
The choice was made on validation only: the policy fit gives 0% validation clean
abstention, against 90.6% for the band fit at the same α and β. The fitted thresholds
cross at **0.4913**, so in scope the band has **no uncertainty region**: UNCERTAIN comes
only from the abstention conditions. The reason is the data: on validation the payload
rule catches 5,996 of 6,000 stego images. The 4 it misses score 0.31, 0.33, 0.599 and
0.600, so there are no stego images left in the old 0.35–0.55 band.

The file records the validation counts and in-sample rates (FPR 0.05%, miss 0.03%) and
the checkpoint SHA-256 (`e10dbbaa…`, run2). A policy fit with the payload rule switched off
is refused at load time (ValueError), because its miss rate would no longer be what was
validated.

Re-fit after any checkpoint change:

```
.venv-gpu/Scripts/python tools/extract_decision_components.py --manifest data/processed/manifest_val.csv --parts spatial --out reports/decision_policy/components_val_spatial.csv
.venv/Scripts/python tools/extract_decision_components.py --manifest data/processed/manifest_val.csv --parts classical,payload --out reports/decision_policy/components_val_classical.csv
(same two commands for manifest_test.csv)
# current components (near-uniform tiles skipped, §8): reports/near_uniform_tiles/components/
.venv/Scripts/python tools/evaluate_decision_policy.py --alpha 0.001 --beta 0.05 --fit_mode policy --write_policy models/decision_policy.json
```

## 4. Measured comparison on the held-out test split

Full test split, 8,000 images (2,000 clean / 6,000 stego), the same images for every
policy. The test split was not used to choose anything. Wilson 95% intervals; abstentions
count as neither right nor wrong.

| Policy | Coverage | Selective error | FPR (all clean) | FNR (all stego) | Clean abstain |
|---|---|---|---|---|---|
| legacy (0.55 / 0.35 band + payload rule) | 95.9% [95.5, 96.3] | 0.01% [0.00, 0.07] | 0.00% [0.00, 0.19] | 0.02% [0.00, 0.09] | 16.3% |
| **fitted policy (shipped)** | **100.0%** | 0.01% [0.00, 0.07] | 0.00% [0.00, 0.19] | 0.02% [0.00, 0.09] | **0.0%** |
| band fit (alternative, + payload rule) | 80.5% | 0.00% [0.00, 0.06] | 0.00% | 0.00% [0.00, 0.06] | 77.8% |
| band fit, payload rule off | 43.6% | 19.3% | 0.00% | 11.2% | 77.8% |
| legacy, payload rule off | 81.2% | 39.6% | 0.00% | 42.9% | 16.3% |

On these in-scope images, the fitted policy and the legacy policy make the same STEGO
decisions: 5,999 / 5,999 identical, 0 false alarms, and the same single missed url_ip
image. The only change is that the 326 clean images the legacy band left UNCERTAIN are now
(correctly) NO STEGO DETECTED. The shipped policy's thresholds give the same verdicts as
"legacy with UNCERTAIN counted as clean" on this split. The improvement from the policy
is therefore not accuracy on clean, in-scope inputs. It is how the verdict behaves when
something is wrong:

| Degraded scenario (same test images) | Legacy | Fitted policy |
|---|---|---|
| payload-structure check failed | coverage 81.2%, **FNR 42.9%**, selective error 39.6% | coverage 29.6%, FNR 0.00%, selective error 0.00% (abstains on all clean, ethereum and url_ip images) |
| spatial branch missing | coverage 100%, FNR 0.03% (rescued by the payload rule) | coverage 75.0%, FNR 0.00%; every clean image abstains (`detector_unavailable`) |

So with a working payload check, a missing spatial model costs the legacy policy nothing on
this dataset. The new policy then abstains on clean images, more cautious than this data
requires. That is the cost of not deciding CLEAN from an incomplete score whose thresholds
were not fitted for it.

## 5. Trade-offs and configuration

- `alpha` (false-alarm target): lower values move `stego_threshold` up. 2,000 validation
  clean images support α ≥ 1/2001 ≈ 0.0005. On val: α = 0.001 → 0.4913, α = 0.01 → 0.4675,
  α = 0.05 → 0.4101, with in-sample FPR 0.05% / 0.95% / 4.95%.
- `beta` (miss target): only matters when the band has an uncertainty region. With the
  band fit, β = 0.05 → clean threshold 0.2471, and 90.6% of validation clean images
  abstain. β = 0.5 → 0.3929 and 7.5% abstain, but the band then misses half the stego.
  That is the price of not relying on the payload rule.
- **policy vs band fit:** the policy fit trusts the payload-structure rule for the CLEAN
  side. On textured covers that rule still has 99.6–100% TPR at E ≥ 5, with null E ≤ 1.34
  (`reports/evaluation_full/sequential_lsb_diagnostic/`). So it is not only the black-top-row
  artifact; that artifact mattered for the lower E ≥ 1.17 cut. But the rule is specific to
  sequential LSB text from pixel (0, 0). Any other embedding (random order, encrypted
  payload, a different start) is outside the validated scope. There, NO STEGO DETECTED is
  unsupported under either fit: the fused score cannot tell clean images from 40% of this
  dataset's stego images. Use the band fit (`--fit_mode band`) to make CLEAN depend on the
  fused score alone; expect most clean images to become UNCERTAIN.
- `required_branches`, `require_payload_check`, `abstain_on_unsupported_input`,
  `min_image_side`, `abstain_on_resampled_input` (the upscaling-check switch),
  `resampling_threshold` and `payload_override` are fields of the policy file. A file
  without the two resampling fields (such as the shipped one) gets the defaults: on, 0.91. A policy-fit file
  must keep the payload rule.
- Configuration: `STEGOSHIELD_DECISION_POLICY_FILE` (default `models/decision_policy.json`).
  A missing file gives the built-in policy: the legacy 0.55 / 0.35 band plus all abstention
  conditions, `thresholds.source` "legacy hand-set band". An unreadable or invalid file
  gives the built-in policy, a warning in the response and `decision_policy.problem` in
  `/health`. The file is read per analysis and cached by mtime, so a re-fit applies without
  a restart.

## 6. What is and is not claimed

- The validation rates in `decision.validation` are in-sample rates on this project's
  validation split. The test results above are the held-out check. Neither is the
  probability that a given result is wrong, and the UI and report say so.
- All rates are for RGB PNG images from this dataset (512 × 512, sequential LSB text
  payloads, five script families). Photographs, other embedders, rescaled images (nearest
  ×2 raised the SRNet clean FPR from 0.5% to 28.5%) and JPEG are not covered. JPEG,
  undersized images and nearest-neighbour (integer factor) or bilinear ×2 upscaled images
  are detected as unsupported; bicubic / Lanczos upscaling and non-integer nearest factors
  are not (§7).
- The policy does not tell images apart that no detector separates (clean vs. a payload
  the prefix rule cannot read). It can only abstain or rely on the payload rule.
- Tests: `tests/test_decision_policy.py` covers threshold boundaries (inclusive STEGO,
  strict CLEAN, equal thresholds, disabled sides), missing branches, non-finite and
  out-of-range scores and evidence, JPEG and undersized input, checkpoint mismatch, policy
  file loading and fallback, the conformal fit, the API / report / dashboard plumbing, and
  both tools on synthetic data.

## 7. Upscaled-input check (`unsupported_input`, added 2026-10-16)

Code: `app/ensemble/resampling.py` (`resampling_evidence`), called by `fusion.analyze` when
`abstain_on_unsupported_input` and `abstain_on_resampled_input` are both on. It reads the
RGB pixel array only (no mode, alpha, metadata or file size: in this dataset clean files are
RGBA with metadata and stego files RGB). Cost: about 10–30 ms for a 512 px image, 70–250 ms
at 1024 px, about 1 s at 4096 px.

**What it measures.** For each axis it counts, per phase of periods 2–5, the adjacent line
pairs that are not exactly identical (nearest-neighbour duplication), and, per phase of
period 2, the positions where the third difference exceeds uint8 rounding (|Δ³| > 4;
bilinear ×2 makes every other position an exact linear mix). Phase score =
1 − (c_phase + 1) / (c_other + 1). A pattern must appear on **both** axes (min over axes);
the image score is the larger of the two pattern scores. Natural flat regions are identical
at every phase, so they do not raise the score.

**Threshold, chosen on val only** (`tools/evaluate_resampling_check.py`): the smallest 0.01
step above every val genuine score. Val genuine (2,000 clean + 6,000 stego, unmodified):
median 0.009, p99 0.148, p99.9 0.361, max **0.900** (clean cover 07355, an icon with
grid-aligned edges; its three stego versions score ≤ 0.474) → **`resampling_threshold`
0.91**. For exchangeable images the chance that a new genuine image exceeds the val maximum
is ≤ 1/2,001 over cover groups.

**Measured** (`reports/resampling_check/summary.md`, `results.json`, `scores_{val,test}.csv`;
copies made in memory from the RGB decode of a seeded 500 + 500 sample per split):

| input | val clean / stego flagged | test clean / stego flagged |
|---|---|---|
| unmodified images (false flags) | 0/2,000 · 0/6,000 | **0/2,000 · 0/6,000** (95% CI ≤ 0.19% / 0.06%) |
| nearest ×2 | 500/500 · 500/500 | 499/500 · 500/500 |
| nearest ×3 | 500/500 · 500/500 | 499/500 · 500/500 |
| bilinear ×2 | 500/500 · 500/500 | 500/500 · 500/500 |
| nearest ×1.5 / ×1.25 | 0/500 · 0/500 (1/500 clean at ×1.25) | ≤ 1/500 |
| bilinear ×1.5, bicubic ×2, Lanczos ×2 | 0/500 | 0/500 |
| bilinear ×0.5, Lanczos ×0.9 (downscales) | 0/500 | 0/500 |

Robustness copies `resize_nearest_x2` (`reports/robustness/srnet_run2_test_200/`,
regenerated from the kept originals; 800/800 sha256 match the recorded copies): flagged
200/200 clean and 600/600 stego, including all 57 clean copies SRNet scored ≥ 0.81. Final
verdict with the shipped policy (recorded SRNet scores, recomputed classical vote and
payload evidence), without → with the check:
- clean: 199 CLEAN → UNCERTAIN, 1 STEGO DETECTED → UNCERTAIN;
- stego: 491 stay STEGO DETECTED (payload rule), 102 CLEAN → UNCERTAIN (misses removed),
  7 STEGO DETECTED → UNCERTAIN.

**Why SRNet false-alarms on upscaled icons.** SRNet scores an all-black 256 px tile 0.818
(flat blue 0.36, flat grey 0.33). Upscaling ×2 by *any* method turns the transparent-black
corners of these icons into whole black tiles, so on 200 val clean covers SRNet ≥ 0.81 was
15.5% for nearest, bilinear **and bicubic** ×2 (5% at ×1.5), against 0% for the originals.
With classical vote 0 that tile gives confidence 0.4908, just below the shipped 0.4913, so
the final verdict rarely became STEGO: 0–1 of 200 upscaled clean copies per method (3/200
at ×1.5). The check therefore mainly withholds verdicts the detectors were never validated
for; it does not cover bicubic / Lanczos upscaling, which carry the same black-tile risk.

**Not detected:** bicubic / Lanczos upscaling, non-integer nearest factors (Pillow's
rounding makes the copies irregular), upscaling of one axis only, and upscaled images
modified afterwards (noise, re-compression, or a payload embedded across many lines; a short
payload in the first row already pulls the column axis below 0.91, but the payload rule
then decides). Switch off with `"abstain_on_resampled_input": false` in the policy file.
Tests: `tests/test_resampling_check.py` (58).

## 8. Near-uniform tiles are skipped by the spatial score (added 2026-10-16)

Code: `app/spatial_dl/predict.py` (`NEAR_UNIFORM_MIN_FRACTION`, `dominant_colour_fraction`,
`near_uniform_flags`, `select_scored_tile`), used by `predict_spatial_dl`, the Grad-CAM tile
in `fusion.analyze` and `/localize`. Evidence: `reports/near_uniform_tiles/summary.md`.

**Problem.** SRNet run2 scores a 256 px tile that is almost one colour by its flat
background: about 0.81–0.82 for any tile ≥ 95% black (all-black 0.818), clean or stego. A
black tile carrying a sequential LSB payload of up to 256 bytes also scores 0.818; only at
about 1 KB (96% black) does the score rise, to 0.90. The old shipped threshold 0.4913 was
itself 0.6 × 0.8189, set by one val clean image with such a tile. Upscaling these icons by
any method (nearest, bilinear, bicubic, Lanczos) makes whole black corner tiles, so 15–20%
of upscaled clean copies sat 0.0005 below that threshold (confidence 0.4908).

**Rule.** A tile is *near-uniform* when ≥ 95% of its pixels share one exact RGB value. Such
tiles are still scored and listed in `tile_scores`, but the image-level score is the max over
the other tiles. `branch_results.spatial_dl` reports `skipped_tiles`
(`[{index, dominant_fraction, reason: "near_uniform"}]`), `near_uniform_min_fraction` and
`aggregation: "max over non-uniform tiles"`. If **every** tile is near-uniform, the spatial
branch gives no score (`not_applicable: true`, `excluded_reason`). This is not a failure:
`degraded` stays false and there is no Grad-CAM (`explanation.status: "not_applicable"`).
The policy reports `unsupported_input` with `check: "uniform_tiles"` instead of
`detector_unavailable`: no validation image was like this, so the result is UNCERTAIN
unless the payload rule fires. `decision.input_checks.uniform_tiles.all_tiles_uniform` says
which case applied. Small payloads in flat areas stay covered by the payload-structure rule.

**Choice of 0.95, on val only** (`reports/near_uniform_tiles/val_selection.txt`, per-tile
SRNet scores of all 32,000 val tiles). This is the smallest grid value at or above which no
val stego tile scores above the flat-black level (max 0.8189; stego-vs-clean tile AUC 0.47).
Tiles at 90–95% still carry evidence (stego up to 0.988, clean ≤ 0.794). At 0.95, 44 val
tiles are skipped, changing the score of 14 clean and 16 stego images. Each changed stego
image scored exactly what its clean cover scored, so SRNet had no payload evidence there.
No val or test image is all-uniform.

**Thresholds re-checked on val, not lowered.** Re-running the fit (§3) on the new scores
gives a conformal minimum of **0.475** (the next val clean score, 0.7917). But upscaled
copies of val clean covers now reach confidence 0.4820. At 0.475, 32–33 of 200 nearest /
bilinear / bicubic ×2 copies would be STEGO DETECTED, against 0–1 before. The shipped file
therefore keeps **0.4913**. That is a valid choice under the same α / β, with val FPR now
0/2,000 (was 1/2,000) and miss 2/6,000. It is recorded in `thresholds_source` and
`validation.threshold_choice`, with `spatial_aggregation` and `near_uniform_min_fraction`.

**Measured** (`reports/near_uniform_tiles/split_comparison.json`, `upscaled_*/`):

| | val FPR | val FNR | test FPR | test FNR | coverage |
|---|---|---|---|---|---|
| before (plain max, 0.4913) | 1/2,000 | 2/6,000 | 0/2,000 | 1/6,000 | 100% |
| **shipped (skip, 0.4913)** | **0/2,000** | 2/6,000 | **0/2,000** | 1/6,000 | 100% |
| rejected (skip, re-fit 0.475) | 1/2,000 | 2/6,000 | 0/2,000 | 1/6,000 | 100% |

Test per-family STEGO rates are unchanged: ethereum 1,247/1,247, html_js 1,167/1,167, js
1,188/1,188, powershell 1,164/1,164, url_ip 1,233/1,234. All 8,000 test verdicts are the
same as before.

Upscaled clean copies, 200 seeded covers per split, final verdict without the upscaling
check (§7) / SRNet ≥ 0.81:

| variant | val before → shipped | test before → shipped | test, rejected 0.475 |
|---|---|---|---|
| nearest ×2 | 0 → 0 STEGO · 31 → 0 | 0 → 0 · 41 → 0 | 50 |
| bilinear ×2 | 1 → 0 · 31 → 0 | 1 → 0 · 40 → 0 | 50 |
| bicubic ×2 | 1 → 0 · 31 → 0 | 1 → 0 · 41 → 0 | 50 |
| nearest ×1.5 | 3 → 0 · 10 → 0 | 1 → 0 · 10 → 0 | 6 |
| bilinear ×1.5 | 3 → 0 · 9 → 0 | 0 → 0 · 10 → 0 | 7 |

The highest confidence on these copies is now 0.4820 on val and 0.4845 on test, against
0.4913. The margin is about 0.007–0.01, not a large one: tiles 90–95% black still score
about 0.78–0.81.

**Limitations.**
- A tile that is ≥ 95% one colour with a payload of about 0.5–1.6 KB inside it is skipped,
  although SRNet would score it higher (synthetic black tile with 1 KB: 0.90). In this
  dataset such payloads are sequential text, which the payload rule catches.
- Switching the rule off (`near_uniform_min_fraction=None`, or
  `tools/extract_decision_components.py --spatial_plain_max`) is for comparison only. The
  shipped thresholds were checked with the rule on.

Tests: `tests/test_near_uniform_tiles.py`.


## 9. Secondary trigger from the robust SRNet (added 2026-10-17; shipped OFF)

Optional rule 4 of the policy: when the final verdict would be **CLEAN** and the second
spatial model (robust SRNet, `models/spatial_srnet_robust.pt`, report-only) scores at least
`secondary_trigger_threshold`, the verdict becomes **UNCERTAIN** with reason
`secondary_model_flag`. It **never produces STEGO_DETECTED** and never changes a STEGO or
UNCERTAIN outcome, so it cannot add false STEGO verdicts; its cost is clean images withheld.
It applies only when the loaded robust checkpoint matches `secondary_model_sha256`
(otherwise a non-blocking `secondary_not_validated` caution). The response carries
`decision.secondary_trigger` (enabled, threshold, score, checked, validated_for_model, fired).

Fields: `secondary_trigger_threshold` (None = off), `secondary_model_sha256`,
`secondary_validation`. Old policy files load with the trigger off.

Fit: `tools/fit_secondary_trigger.py --gamma G` picks, on **validation** clean images only,
the smallest t with (1 + #clean >= t) / (n_clean + 1) <= G, and evaluates the frozen t on
test, the synthetic evasion set (`tools/export_synthetic_variants.py`) and upscaled copies.

Measured (evidence `reports/secondary_trigger/results.json`):

| | without trigger | with trigger, pre-set G = 1% (t = 0.006) |
|---|---|---|
| val clean withheld | 0 | 19-20 / 2,000 |
| **test clean withheld** | 0 | **109 / 2,000 (5.45%, CI 4.5-6.5)** — exceeds the 1% budget |
| test stego reported CLEAN | 1 / 6,000 | 0 |
| evasion set stego reported CLEAN | **414 / 800** | **3 / 800** |
| evasion set clean withheld | 0 | 9 / 200 |
| upscaled clean copies withheld (nearest x1.5 / bilinear x1.5 / bicubic x2) | 0 | 48.5% / 24% / 35% |

The pre-set budget does not hold on test: the robust model's clean scores have a heavier
tail on test than on validation (also seen in the promotion check). Diagnostic only (chosen
after seeing test, so not a held-out result): G = 0.1% gives t = 0.5295, test clean withheld
9 / 2,000 (0.45%), evasion stego still CLEAN 4 / 800, evasion clean withheld 0 / 200, upscaled
copies withheld 7-14 / 200, no STEGO verdicts anywhere. **The shipped policy keeps the
trigger off**; enabling it is a deliberate choice recorded in PROGRESS.md.

## 10. The score band alone no longer reports STEGO ("abstain-v3", shipped 2026-10-22)

**Why.** On clean images from outside this project's dataset, the deployed abstain-v2 policy
reported STEGO DETECTED for 109 of 897 NINJA covers (12.2%, `docs/independent_clean.md`).
On 1,200 COCO val2017 + DIV2K validation images it did so for 319 (26.6%). All but one came
from the score band: the classical STEGO vote (+0.4) or a high SRNet score. Inside the
project's dataset the payload-structure rule decides 5,998 of the 5,999 correct STEGO results
on test, so the band adds almost no in-scope detection.

**Change.** New policy field `band_decides_stego` (default `true`, so older files load
unchanged). In the shipped `models/decision_policy.json` ("abstain-v3") it is `false`. When
the band says STEGO and no other reason blocks it, the verdict becomes UNCERTAIN with the
blocking reason `band_only_evidence` ("Detector score alone, no payload evidence"). The
payload-structure rule still reports STEGO DETECTED, and CLEAN, the thresholds (0.4913), the
input checks and the secondary trigger are unchanged. `/health` reports
`decision_policy.score_alone_can_flag`, the API `decision.band_decides_stego`; the report
and the dashboard band text say that a high score alone gives UNCERTAIN.

**How it was chosen** (`tools/compare_false_alarm_fixes.py`, `reports/false_alarm_fix/`).
Four candidates were defined before any run: C1 is this change; C2 counts the classical vote
only when SRNet ≥ g; C3 abstains on JPEG-blocking traces; C4 raises the band threshold. C2 and
C4 were fitted on an external fit half (1,200 COCO + DIV2K images). Two constraints were
checked on project val (stego STEGO→CLEAN ≤ 0.1%, no added clean false STEGO). The selection
was made on an external validation half (1,200 images, no overlap with NINJA or the project
data, `tools/prepare_external_clean.py`):

| Candidate | Val false STEGO | Val UNCERTAIN |
|---|---|---|
| abstain-v2 | 319 (26.6%) | 8 |
| **C1 (shipped)** | **0** | 327 |
| C2, g = 0.8 | 50 (4.2%) | 8 |
| C3 | 319 (no effect: the project's icons reach blocking score 29.4, photos ≤ 1.9) | 8 |
| C4, T = 1.0 | 0 | 8 (2 project-val stego STEGO→CLEAN) |

C1 and C4 tied, and the pre-set tie order chose C1. C4 would have called those images CLEAN, a
silent miss; C1 reports them for review.

**Frozen final check** (run once, after the selection was written):

| Set | abstain-v2 | abstain-v3 |
|---|---|---|
| Project test, de-leaked (1,980 clean / 5,940 stego) | 0 false STEGO, 1 stego CLEAN | 0 false STEGO, 1 stego CLEAN, 1 stego UNCERTAIN (acceptance: passed) |
| test_b64 / test_zip, de-leaked | 0 false STEGO, 0 missed | unchanged |
| NINJA covers (897 clean, untouched until then) | **109 false STEGO**, 27 UNCERTAIN | **1 false STEGO** (payload rule), 135 UNCERTAIN |
| Synthetic evasion set (800 stego) | 386 STEGO, 414 CLEAN | 45 STEGO, 341 UNCERTAIN, 414 CLEAN |
| Upscaled clean copies (1,000) | 0 STEGO, 400 UNCERTAIN | unchanged |

Run through `decide` with the shipped file, abstain-v3 gives the same verdicts as the C1
simulation on all 11,097 images checked.

**Cost.** About 15% (NINJA) to 27% (COCO + DIV2K) of independent clean images now get
UNCERTAIN instead of a verdict. Detections that rested on the score alone, such as 341 evasion
images, become review flags instead of STEGO DETECTED. A firm STEGO DETECTED now needs the
embedded-text payload signal, which is specific to this dataset's sequential LSB embedding.
The previous file is kept at `reports/false_alarm_fix/decision_policy_before_abstain_v2.json`.

### Evaluating a new PNG cohort

Use a CSV with columns `path,source_id,label`. Paths are relative to the CSV.
Labels are `clean` or `stego`. Give each original and all its derivatives the same
stable source ID. Supply a text file listing all previously used source IDs, one
per line, including training, validation, prior tests and exploratory work.
Check source provenance and near duplicates separately. The tool checks exact
pixel duplicates within the CSV and matches IDs against the supplied list.

Run from the project root with the project environment active.

```powershell
python -m tools.evaluate_png_release cohort.csv --exclude prior_ids.txt --out reports/png_release/new.json
```

Use a new output filename per run. Review errors before interpreting rates.
An uncertain result counts separately from a missed detection or false alarm.

## 11. JPEG review policy (2026-12-25)

The shipped policy now returns `UNCERTAIN` for all JPEGs. Both JPEG thresholds are null.
DCTR scores are display-only. Two known positive ALASKA images (JUNIWARD and UERD
41593.jpg) previously returned `CLEAN`. Keep JPEG clearance disabled until independent
validation supports it. The model metadata and previous validation results remain for audit.

### Historical DCTR clearance rule (2026-10-26)

**Change.** New policy fields `jpeg_stego_threshold`, `jpeg_clean_threshold`,
`jpeg_model_sha256`, `jpeg_scope`, `jpeg_validation` and `jpeg_decides_stego` (all off by
default, so older files load unchanged). When a JPEG is inside `jpeg_scope` (grayscale,
standard quality 75, 512×512) and was scored by the fitted DCTR model, `decide` uses the DCTR
score instead of the pixel branches, which do not apply to JPEG: below 0.2736 → CLEAN (rule
`jpeg_dctr`, caution `jpeg_detector_only`); from 0.2736 up to 0.9508 → UNCERTAIN
(`borderline_score`); at or above 0.9508 → UNCERTAIN (`band_only_evidence`), because the shipped
file sets `jpeg_decides_stego: false`. Other JPEGs keep `unsupported_input`, and the message
lists why the rule did not apply. PNG/BMP handling is identical to abstain-v3.

**API and dashboard.** `decision.jpeg_rule` {enabled, applied, problems, score, decides_stego};
`/health` `decision_policy.jpeg_rule` and JPEG model notes; `/ready` `jpeg_dctr.display_only`
is false while the rule is on. The dashboard meter shows the DCTR score against the no-stego
line; the report adds a "DCTR JPEG rule" threshold row and a JPEG limitation.

**Evidence.** Thresholds fitted on ALASKA validation only; test scored once: clean false STEGO
0.74%, stego below the no-stego line 6.5% (J-UNIWARD 10.4%). Clean COCO/DIV2K images converted
to in-scope JPEGs crossed the STEGO line 10.6% of the time (127 / 1,200), so the rule does not
report STEGO. Full tables: `docs/jpeg_dctr.md`. Tool: `tools/fit_jpeg_verdict.py`.

**Not claimed.** No stego JPEG from outside ALASKA has been measured, so the miss rate of a
JPEG NO STEGO DETECTED outside ALASKA is unknown. Colour JPEGs, other qualities and other sizes
get no verdict.
