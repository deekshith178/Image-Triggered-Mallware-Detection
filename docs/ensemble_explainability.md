# Ensemble fusion and Grad-CAM explanations

How StegoShield combines its detectors into one verdict, what each number in the
`/analyze` response means, and what the heatmap can and cannot tell you.
Code: `app/ensemble/fusion.py`, `app/explain/gradcam.py`, `app/spatial_dl/predict.py`.
Tests: `tests/test_fusion_explainability.py`, `tests/test_tiled_explanation.py`.

## 1. Component scores

| Branch | Score that is fused | Range | Meaning | When it is missing |
|---|---|---|---|---|
| `classical` | consensus **vote** | {0, 0.5, 1} | Chi-Square, RS and SPA on luma: 2+ flags = 1.0, one corroborated flag = 0.5, none = 0.0. Escalated to 1.0 when RS on any single R/G/B plane estimates ≥ 0.05 bpp; forced to 0.0 when every channel is < 0.02 bpp and Chi-Square is clean. | Detector raises or returns a non-finite estimate → excluded, `degraded: true`, `estimated_payload` omitted. |
| `spatial_dl` | max-over-tiles softmax P(stego) | [0, 1] | SRNet/ZhuNet output on the most suspicious 256×256 tile; tiles ≥ 95% one colour are skipped (`skipped_tiles`, docs/decision_policy.md §8). Uncalibrated network output. | No trained checkpoint, inference error, or non-finite/out-of-range score → excluded, `degraded: true`. |
| `jpeg_dl` | softmax P(stego) | [0, 1] | JPEGNet; only for JPEG input. | Not applicable to PNG/BMP. For JPEG input without a trained checkpoint → excluded, `degraded: true`. |

The RS payload estimate (`branch_results.classical.estimated_payload`, with its `channel`)
is shown for context. It is **not** what gets fused; the vote is.

These scores are **not on a common scale**. A 0.5 vote ("one detector flagged") and a 0.5
SRNet output ("the network can't tell") mean different things. Neither is a calibrated
probability.

## 2. Ensemble formula

```
W       = FUSION_WEIGHTS_JPEG  if the JPEG branch produced a usable score
          FUSION_WEIGHTS       otherwise
        FUSION_WEIGHTS      = {spatial_dl: 0.60, classical: 0.40}
        FUSION_WEIGHTS_JPEG = {spatial_dl: 0.45, jpeg_dl: 0.35, classical: 0.20}
A       = branches in W with a usable score (present, finite, in [0, 1])
w_i     = W_i / Σ_{j∈A} W_j                      # renormalised over A
conf    = round(Σ_{i∈A} w_i · s_i, 4)
verdict = STEGO_DETECTED if conf ≥ 0.55
          UNCERTAIN      if conf ≥ 0.35
          CLEAN          otherwise
```

- These weights and thresholds are the hand-set values from the 2026-10-07 calibration.
  They are not learned. `test_fusion_configuration_matches_documented_values` fails if
  someone changes them, so any change has to come with a new evaluation.
- The band verdict (`fusion.verdict`) is decided on the **rounded** confidence that is
  reported, so the two always agree at the boundaries. Since 2026-10-16 the band uses the
  decision policy's thresholds (`fusion.thresholds`, with `source`; 0.55 / 0.35 without a
  policy file), and the top-level `verdict` comes from the decision policy
  ([decision_policy.md](decision_policy.md)): the payload-structure rule, then abstention
  (UNCERTAIN with a reason) when a required branch is unavailable, a score is non-finite or
  the input is outside the validated scope, then the band. `decision.legacy` keeps the
  pre-policy verdict for comparison.
- If no branch is usable, `NoValidDetectorError` is raised (the API returns 500). The
  system doesn't make up a verdict.
- `confidence` is a heuristic decision score. It is not P(stego).

### What the response exposes

- `fusion_weights`: the normalised weights of the included branches. Excluded branches
  are left out entirely, never shown with weight 0. This is the existing contract.
- `fusion.components[]`: one entry per branch, with `score`, `base_weight`, normalised
  `weight`, `contribution = weight × score` and `included`, plus a `reason` when the
  branch is excluded. Included contributions sum to `confidence` (±1e-3 from rounding).
- `fusion.base_weights`, `fusion.thresholds`, `fusion.formula`, `fusion.score_definitions`.
- `branch_results.spatial_dl.tile_scores`: every tile's score, so the max aggregation can
  be checked by hand.

The dashboard draws the contributions as a stacked bar under the combined score. It also
labels each branch row with its fusion weight and contribution, and lists excluded
branches with the reason.

### Payload-structure override (added 2026-10-16)

`branch_results.payload_structure` runs `prefix_lsb_text`
(`app/classical/sequential_lsb.py`, see docs/sequential_lsb_detector.md) on the decoded RGB
pixels. It is **not fused**: it has no weight, is not in `fusion.components`, and never
changes `confidence`.

    if payload_structure.evidence >= 5.0 and fusion.verdict != STEGO_DETECTED:
        verdict = STEGO_DETECTED      # verdict_override.applied = true, with a reason

- It can only raise the verdict (CLEAN or UNCERTAIN → STEGO_DETECTED), never lower it.
- Threshold E ≥ 5.0 is the detector's own default cut, chosen on validation data that
  included textured covers. The lower cut frozen for evaluation on val (E ≥ 1.17) is not
  used, because it relied on this dataset's black, transparent top rows.
- It assumes sequential LSB replacement from pixel (0,0) with a text-like payload, which is
  how this dataset was made. It is not a general steganalysis method: encrypted, compressed
  or randomly scattered payloads get past it, and its false-alarm rate on ordinary photos
  is unmeasured.
- Not applicable to JPEG input. If it raises, it is reported unavailable, no override is
  applied, `degraded` is true and a warning is added.
- The response always has `verdict_override` (`applied`, `rule`, and when applied
  `from_verdict`, `to_verdict`, `reason`). The dashboard shows a "Payload structure" row
  (text evidence, "not in combined score") and a red notice when the override applied.
- `evaluate.py --detectors ensemble` takes its prediction from `verdict` and its score
  from `confidence`, so ensemble TPR/FPR now include overrides while ensemble ROC-AUC does
  not.

## 3. Tiling and coordinates

- Full-image and tiled inference share one preprocessing path:
  `load_image_np → spatial_windows → _to_tensor`. Pixels are cropped and never resampled,
  and values are scaled to [0, 1].
- `tile_windows_np` covers the image with non-overlapping 256×256 tiles. The last
  row/column is shifted back to the image edge, so edge tiles can overlap their
  neighbours. The image score is the **maximum** tile score; the first argmax wins ties.
- An image smaller than 256 px in either dimension is first enlarged with nearest-neighbour
  and then tiled. Its bounds have `coordinate_space: "nearest_expanded"`.
  - Fixed 2026-10-15: before this, such images were scored on a single centre crop, so a
    100×300 image never had columns 0–21 or 278–299 scored. That is where a sequential
    top-left payload starts.
- `tile_bounds_to_original` maps any tile back to original-image pixels. It uses the
  exact source indices that PIL's NEAREST resize reads. The response carries both forms:
  - `winning_tile` / `explanation.tile`: in scoring coordinates.
  - `winning_tile_original` / `explanation.tile_original`: in original pixels.
  - `explanation.image_size`: the size of the analysed image.

## 4. Grad-CAM

- **Window explained:** the winning tile, found by index into the same `spatial_windows`
  list that produced the score. The Grad-CAM forward pass recomputes P(stego) on that
  tile and stores it in `explanation.explained_score`. If it differs from the reported
  score by more than 1e-3, `score_consistent` is false and a warning is added.
- **Target:** `logit_margin` = logit(stego) − logit(clean). For a two-class softmax,
  P(stego) = sigmoid(margin), so this is the quantity the reported score depends on.
  `generate_gradcam_overlay` still defaults to the raw logit for other callers.
- **Layer:** taken from the `gradcam_layer` attribute on the model, then the registry
  (`SRNet → layer11`, `ZhuNet → block2`), then `layer11`.
- **When Grad-CAM is skipped:** if no layer resolves, the layer's output isn't a 4-D
  feature map, or the head isn't a single (1, C) logit row, `explanation.status` is
  `"unsupported"` and a warning is added. The verdict is still returned. With no trained
  checkpoint, status is `"unavailable"`. If no region raised the score, the map is all
  zero, status is `"empty"`, and a warning is added.
- **Hooks:** hooks are removed after every call. Before this fix they accumulated on the
  process-wide cached model, one pair per request.
- **Visual outputs:**
  - `explanation.gradcam_b64` / `gradcam_url`: a 50/50 blend of the tile and a jet heatmap
    (unchanged).
  - `explanation.heatmap_b64`: an RGBA heatmap whose alpha equals the normalised value, so
    zero attribution is transparent.

  The dashboard positions this RGBA heatmap over the original image at `tile_original`,
  outlines the tile, and provides an opacity slider (default 70%) and a colour legend
  ("low → high relative attention"). If the browser's decoded size differs from
  `image_size` (for example, EXIF rotation), it hides the full-image overlay and shows
  only the tile close-up.
- **Movable tile (2026-10-16):** the dashed box can be dragged (mouse or touch), moved with
  the arrow keys (16 px, Shift 64 px, Home resets), or placed by tapping the image. On release
  the dashboard re-sends the selected file to `POST /explain/tile` (`file`, `left`, `top` in
  original pixels) and draws the returned heatmap at that window. `EnsembleDetector.explain_window`
  cuts the window from the original pixels exactly like a scoring tile, with no resampling,
  and moves it inside the image if it overhangs an edge. It returns `tile`, `requested`,
  `moved_inside_image`, `score` (uncalibrated P(stego) of that window only), `status`,
  `heatmap_b64`, `gradcam_b64` and `caveat`. Nothing is written to disk.
  - Moving the box never changes the verdict or `confidence`.
  - At the scored tile it reproduces the spatial score (tested).
  - The old heatmap is hidden while the box moves, because it belongs to the old position.
  - Disabled when the image is no larger than one window (the endpoint returns 422) and when
    no trained checkpoint is loaded (503).
  - On `image_04008_js_0.png` the window score is 0.997 at (0, 0), 0.977 at (128, 0) and
    0.417 at (256, 256): the location dependence measured in the robustness run.

- **Whole-image region map (experimental, 2026-10-16):** `POST /localize` runs Grad-CAM on
  every scoring tile and pastes the unnormalised maps onto the original pixel grid, so all
  tiles share one colour scale, and returns every tile's score. It is a separate endpoint
  and dashboard panel, and it never touches the verdict. See `docs/localization.md`.

Since 2026-10-16 every response also has an `assessment` block (outcome label, per-detector
rows, thresholds with calibration status, limitations) and a downloadable report; see
`docs/analysis_reports.md`. Neither changes the fused score or the verdict.

## 5. Known limitations

1. **The current SRNet checkpoint can't tell clean from stego.** `models/spatial_srnet.pt`
   is the run1 epoch-2 checkpoint and outputs ≈0.505–0.507 for every tile of every image
   (AUC ≈ 0.51, PROGRESS.md 2026-10-14/15). Its contribution is therefore an almost
   constant offset of ≈0.304. In practice, the verdict is decided by the classical vote
   (0 → 0.304 CLEAN, 0.5 → 0.504 UNCERTAIN, 1 → 0.704 STEGO_DETECTED).
2. **The heatmaps from this checkpoint don't explain the detection.** In the worked
   example (`tools/ensemble_explain_example.py`, cover `04001` vs. its `html_js` stego):
   - The stego's changed LSBs are in rows 0–159.
   - Both images pick the bottom-right tile (rows/cols 256–511), which contains 0 changed
     pixels.
   - Both images produce the same heatmap, which highlights the circle's edge.

   This is what a non-discriminative model should do. It shows why a heatmap is never
   evidence of payload location.
3. **Grad-CAM is coarse.** SRNet's `layer11` is 16×16 for a 256×256 tile, so each cell
   covers a 16×16 pixel block, which is then interpolated bilinearly. Sub-block or
   single-row LSB patterns can't be localised.
4. **Normalisation is per tile.** Colours aren't comparable across images, and an image
   with a near-zero raw map still shows a full-range heatmap. `raw_cam_max` is available
   in `generate_gradcam_overlay(details=...)` for diagnosis.
5. **Only one tile is explained.** Other tiles with near-identical scores aren't, even
   when (as above) the tile scores differ by only about 0.002.
6. **Max-over-tiles aggregation raises clean-image scores.** It gives a clean image
   several chances to trip the threshold. Classical scores and SRNet probabilities aren't
   calibrated against each other, so the 0.60/0.40 weights only express a priority, not a
   statistical combination.
7. **The JPEG branch has never contributed.** No `models/jpeg_dl.pt` exists, so it has
   not run in any measured result.

## 6. Reproducible example

```
.venv/Scripts/python tools/ensemble_explain_example.py
```

This writes `reports/ensemble_explain_example/`:

- `example.json` and `example.md`: component scores, fusion components, explanation
  metadata, and heatmap-vs-LSB-change statistics.
- `{cover,stego}_overlay_full.png`: the original image with the heatmap over the
  explained tile.
- `{cover,stego}_overlay_tile.png`: the API's tile close-up.
- `lsb_changes.png`: the ground-truth changed pixels for the pair.

Use `--cover/--stego` to run it on another pair.
