# Suspicious-region localization (experimental)

Added 2026-10-16. This view helps users see **which image regions contributed most to the
spatial model's steganalysis score**. It does not recover a hidden message. It does not
prove where data is embedded. It never changes the image-level result.

## 1. What it produces

`POST /localize` (and the dashboard panel **04 Suspicious regions**) runs the trained
spatial model on exactly the tiles the analysis scores. Those are the `spatial_windows`
grid of 256 px tiles; the last row and column are shifted back to the image edge. It returns:

- **Per-tile scores**: each tile's box in original-image pixels and the model's
  uncalibrated softmax P(stego). The analysis' spatial score is the maximum of these
  (tested to match `branch_results.spatial_dl.tile_scores`). These numbers are the
  model's own outputs and are the most meaningful part of the response.
- **One whole-image Grad-CAM heatmap**:
  - Grad-CAM (logit margin, same target as the existing tile explanation) is computed for
    every tile. Each tile's map is kept **unnormalised** and upsampled bilinearly to the tile.
  - The maps are pasted onto the original grid. Where edge tiles overlap, the maximum is
    kept. The result is then divided by its maximum over the whole image.
  - So, unlike the per-tile explanation in panel 03, colours are comparable *between the
    tiles of one image*. They are still not comparable across images.
  - It is returned as an RGBA PNG whose alpha equals the value (zero attribution is
    transparent). The PNG covers the whole image and is downscaled to at most 1024 px on
    its longest side for transfer; tile boxes stay in original pixels.

It reuses the existing pieces:
- `GradCAM` (new batched `raw_cams` method; hooks are still removed after every call);
- `resolve_gradcam_layer`;
- `spatial_windows` / `tile_windows_np`;
- `tile_bounds_to_original`;
- `heatmap_to_rgba`;
- the upload validation and model lock of `/analyze`.

Code: `app/explain/localization.py`, `EnsembleDetector.localize` in `app/ensemble/fusion.py`,
endpoint in `app/main.py`, panel in `app/static/{index.html,dashboard.js,dashboard.css}`.

## 2. Usage

```bash
curl -X POST -F "file=@image.png" http://127.0.0.1:8000/localize
```

Response (abridged):

```json
{
  "experimental": true,
  "status": "generated",
  "model": "SRNet", "target_layer": "layer11", "target": "logit_margin",
  "tile_size": 256,
  "image_size": {"height": 512, "width": 512},
  "coordinate_space": "original", "scored_on": "input",
  "grid": {"rows": 2, "cols": 2},
  "tiles": [{"index": 0, "row": 0, "col": 0,
             "box": {"top": 0, "left": 0, "height": 256, "width": 256, "coordinate_space": "original"},
             "box_scored": {"top": 0, "left": 0, "height": 256, "width": 256, "coordinate_space": "input"},
             "score": 1.0, "relative_peak": 1.0, "is_highest_score": true,
             "near_uniform": false, "dominant_fraction": 0.4311}],
  "highest_score_tile_index": 0,
  "spatial_score": 1.0,
  "heatmap_b64": "data:image/png;base64,...",
  "heatmap_size": {"height": 512, "width": 512},
  "timing_ms": {"gradcam": 1316.0, "total": 1318.0},
  "notes": [], "caveat": "...", "evaluation": "Qualitative only in the service: ..."
}
```

- `near_uniform` / `dominant_fraction`: tiles with >= 95% of pixels one colour are shown
  but cannot be the highest-scoring tile, exactly as in the analysis
  (docs/decision_policy.md §8); if every tile is near-uniform, `highest_score_tile_index`
  and `spatial_score` are null.
- `relative_peak`: the tile's highest heatmap value on the image scale (0 = nothing in the
  tile raised the score).
- `status`: `"empty"` means no region of any tile raised the score.
- `notes`: undersized images, single-tile images, empty maps and JPEG input.
- The response has no `verdict` or `confidence`. `/analyze` is unchanged: it carries no
  localization fields.

Dashboard: after an analysis, panel **04 Suspicious regions (EXPERIMENTAL)** shows a
**Map suspicious regions** button. Nothing is computed until it is pressed. The dashboard
re-sends the selected file; nothing is stored on the server. The panel shows:
- the original and the overlay side by side (stacked below 480 px);
- a heatmap opacity slider (default 70%);
- a "show tile boxes and scores" toggle;
- a colour legend ("no contribution → strongest in this image");
- a tile-score table (position, score, peak attention);
- the notes, caveat and timing.

The button is disabled, with the reason shown, when no trained spatial model is loaded.

## 3. Supported architectures, inputs and errors

| Case | Behaviour |
|---|---|
| SRNet checkpoint (current `models/spatial_srnet.pt`, run2 epoch 4) | Supported; Grad-CAM at `layer11` (16×16 cells per 256 px tile, i.e. one cell per 16×16 px block). |
| ZhuNet checkpoint | Supported through the registry (`block2`); not exercised with a trained checkpoint (none exists). |
| Any model with a `gradcam_layer` attribute naming a module with a 4-D output and a two-class head | Supported. |
| No resolvable layer, or a layer without spatial extent | 422 "Localization is not supported for this model". |
| No trained checkpoint (untrained fallback) | 503: a map of an untrained network would explain noise. |
| JPEG/DCT branch (`models/jpeg_dl.pt`) | Not localized. The branch is unvalidated and has no checkpoint. |
| PNG / BMP | Supported (decoded to RGB, as in the analysis). |
| JPEG upload | Runs on decoded pixels, with a note that the spatial model was trained on lossless PNG LSB embedding. |
| Image smaller than 256 px on a side | Supported: tiled on the nearest-neighbour enlargement exactly as the analysis does. Boxes and heatmap are mapped back *exactly* to original pixels (each original pixel takes the maximum over the enlarged pixels that copied it). Noted in `notes`. |
| More tiles than `STEGOSHIELD_LOCALIZE_MAX_TILES` (default 64 = 2048×2048) | 422 before any inference; the analysis itself is unaffected. |
| Invalid, oversized or non-image uploads | Same 400/413/415 as `/analyze` (it is in `UPLOAD_PATHS`, so chunked bodies are capped too). |
| Internal error | 500 without internals (details only in the server log). |

## 4. CPU overhead

Measured 2026-10-16 with `tools/evaluate_localization.py`:
- CPU: i5-12450H (Intel64 Family 6 Model 154), torch 2.14.0+cpu, 8 threads, CPU-only `.venv`;
- synthetic noise images, median of 3 runs;
- the run2 SRNet checkpoint.

Evidence: `reports/localization/summary.{md,json}`.

| Image | Tiles | Spatial predict | Full `/analyze` pipeline | Localize, batch 1 (default) | batch 4 | batch 8 |
|---|---|---|---|---|---|---|
| 256×256 | 1 | 0.11 s | 0.55 s | 0.38 s | 0.40 s | 0.38 s |
| 512×512 | 4 | 0.44 s | 0.88 s | 1.58 s | 1.85 s | 1.72 s |
| 1024×1024 | 16 | 1.63 s | 2.42 s | 6.17 s | 7.56 s | 8.10 s |
| 2048×2048 | 64 | 6.94 s | 8.57 s | 23.9 s | 26.4 s | 27.3 s |

- A region map costs about **3.5× the spatial prediction**: ~0.37 s per tile, because each
  tile needs a forward *and* a backward pass.
- For the dataset's 512×512 images, it adds ~1.6 s on top of a ~0.9 s analysis. It is
  only computed when requested.
- Batching windows was slower on this CPU, so the default batch is 1.
- The default tile cap (64) bounds a request to roughly 25 s on this machine. That time is
  spent holding the shared model lock.

## 5. Accuracy: qualitative in the service, one dataset-specific measurement

The service reports localization as **qualitative only** and makes no accuracy claim.

Ground truth *is* derivable for this project's dataset. Each stego image differs from its
cover (same `cover_id`) only in bit 0 of the RGB pixels, written sequentially from pixel
(0,0) in raster order. So `(cover XOR stego) & 1` is a pixel-level change mask.
`tools/evaluate_localization.py` scores the heatmaps and tile scores against these masks on
held-out test pairs and compares them with a "top rows" prior that knows the embedding order.

**These numbers measure this dataset's sequential embedding only.** They are not a general
localization accuracy, they do not transfer to other embedders, and the prior that simply
ranks pixels by row index is the bar the heatmap would have to beat.

Measured 2026-10-16 with `tools/evaluate_localization.py --per-family 40`:
- 200 held-out test stego images (`manifest_test.csv`, 40 per family, seed 42), each
  paired with its cover;
- 0 pairs excluded: every pair differed only in bit 0.

Evidence: `reports/localization/summary.md`, `per_image.csv`.

| Family | Changed px (mean) | Payload rows | Top-score tile contains payload | Random tile | Heatmap max on payload (±16 px) | Heatmap pixel AUC | Top-rows prior AUC | Heat mass on payload / area share |
|---|---|---|---|---|---|---|---|---|
| all | 32,257 | 72.5 | 0.70 | 0.44 | 0.50 | 0.55 | 0.98 | 0.34 / 0.12 |
| ethereum | 103 | 1 | 0.38 | 0.25 | 0.00 | 0.31 | 1.00 | 0.00 / 0.0004 |
| url_ip | 91 | 1 | 0.40 | 0.25 | 0.00 | 0.31 | 1.00 | 0.00 / 0.0003 |
| powershell | 2,956 | 7.8 | 0.78 | 0.50 | 0.55 | 0.68 | 1.00 | 0.15 / 0.011 |
| js | 88,202 | 197 | 0.98 | 0.70 | 0.98 | 0.73 | 0.92 | 0.76 / 0.34 |
| html_js | 69,932 | 156 | 0.98 | 0.51 | 0.98 | 0.74 | 0.98 | 0.81 / 0.27 |

Reading:

- **js / html_js** (large payloads, rows 0 to ~200): the highest-scoring tile almost always
  contains payload, and the heatmap puts 2–3× more mass on changed pixels than their area
  share. The heatmap AUC (0.73–0.74) is still **below the trivial top-rows prior**
  (0.92–0.98).
- **powershell** (≤ ~8 rows): better than random at tile level, with weak pixel ranking.
- **ethereum / url_ip** (~100 LSBs, all in row 0): the map *avoids* the payload (AUC 0.31,
  0% heat mass on it). These are exactly the families where the spatial score is ~chance (0.49–0.50).
- In no family does the heatmap beat a prior that only knows the embedding order. So it
  must not be presented as finding the payload. It shows where the model responded, and
  for large payloads that overlaps the payload because the payload is large.

## 6. Limitations

- Grad-CAM explains the model's response. It can attend to texture, edges or flat areas
  rather than to changed pixels, and it cannot see individual LSB changes: SRNet's
  `layer11` has one cell per 16×16 px block.
- Colours are normalised per image. A strong colour in a clean image is not evidence of anything.
- Tile scores are uncalibrated and inherit the model's weaknesses:
  - near chance for the small ethereum/url_ip payloads;
  - strong location dependence (see `reports/robustness/srnet_run2_test_200/`);
  - clean false positives rise under rescaling.
- Overlapping edge tiles take the maximum of their maps, so the overlap strip can look
  hotter than either tile alone.
- The heatmap PNG is downscaled above 1024 px. That is fine for viewing, but numeric
  analysis should call `localize_regions` directly.
- The image is re-sent and re-scored for every map. With the model lock this blocks other
  analyses for the duration (seconds for 512², tens of seconds near the tile cap).
- No localization for the JPEG/DCT branch, the classical detectors or the payload-structure check.
- The ground-truth comparison covers one dataset with one sequential embedder. Do not
  quote it as general localization accuracy.
