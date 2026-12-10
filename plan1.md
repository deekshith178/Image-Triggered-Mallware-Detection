# Archived worklist — superseded 2026-09-19

Use plan.md and PROGRESS.md. The content below is historical and is not the live worklist.

# plan1.md — Live Worklist

**Created** 2026-08-28. Supersedes `plan.md` for judging completion.

`plan.md` was written against a different project: it specifies BOSSbase / BOWS2 / ALASKA2
covers and WOW / S-UNIWARD / HILL adaptive embedding. This dataset has none of those — it is
8,000 512×512 PNG covers with LSB-replacement script payloads. `plan.md` is kept as the
original 16-week scaffold, but **it cannot be used to decide whether this project is done.**
This file can.

Measured state, corrected claims and the reasoning behind each design decision live in
`PROGRESS.md`. This file is only *what is left*, in dependency order.

---

## Status legend

| | |
|---|---|
| 🔄 | in progress right now |
| ⏳ | ready to start, nothing blocking |
| 🔒 | blocked — the blocker is named |
| ❓ | open question, needs a decision before work starts |

---

## §1 — Spatial DL branch: finish the checkpoint

### 1.1 🔄 Let the SRNet run finish
Running as a background job; log at `logs/spatial_train.log`.

```bash
python -u -m app.spatial_dl.train --epochs 30 --batch_size 12 --patience 5 \
    --num_workers 4 --crop_mode topleft --img_size 256 --arch srnet
```

**Do not restart it, and do not start anything GPU-bound alongside it.** Only ~3.2 GB of the
4 GB VRAM is free, and `tools/bench_throughput.py` measured throughput collapsing 3.5× (27 →
7.8 img/s) once peak allocation reaches ~1.5 GB. A second CUDA process would push it over.

**Acceptance criteria** — all three, or the checkpoint is not usable:
1. Best validation accuracy **> 75.00%** (the majority-class baseline). At or below it the
   model has learned "answer stego" and the number carries no detection information.
2. `models/spatial_srnet.pt` exists and its `crop_mode` field reads `topleft`.
3. `models/spatial_srnet_history.json` shows `val_acc` rising over more than one epoch — a
   single spike is a shuffle artifact.

Record in `PROGRESS.md`: measured min/epoch, best epoch, best val acc, the signed margin over
75.00%, whether early stopping fired, and total wall-clock.

### 1.2 ⏳ Sanity-check the checkpoint before trusting any metric
```bash
python -c "
import torch; ck = torch.load('models/spatial_srnet.pt', map_location='cpu')
print({k: ck[k] for k in ('epoch','best_val_acc','arch','in_channels','img_size','crop_mode','val_majority_baseline','class_weights')})"
```
`crop_mode` must be `topleft` and `in_channels` must be `3`. A mismatch here means every
downstream metric measures the wrong transform.

### 1.3 🔒 If it fails to beat 75.00% — escalation order, do not skip steps
Blocked on 1.1. Each step is cheap and rules out a distinct cause; do not jump to
"train longer".

1. **Overfit 100 images deliberately.** `--max_train_batches 8 --epochs 40` should drive
   train accuracy toward 100%. If it cannot, the bug is in the model or the loss, not the
   data — stop and fix that. This is the single most informative diagnostic and costs ~2 min.
2. **Train on `js` + `html_js` only** (the ~27 KB families, ~0.5 bpp inside the top-left
   crop). If it learns those but not the small families, the pipeline is correct and the
   problem is payload size, which is a reporting question, not a bug.
3. **Try ZhuNet** (`--arch zhunet`). 1.39 M params on 16,000 images with a ~0.11 bpp signal
   may simply be over-parameterised.
4. **`--lr 1e-4`.** SRNet is known to be sensitive to learning rate; 1e-3 with AMP can
   diverge in the first epochs without the loss looking obviously wrong.
5. Only then consider more epochs or a 128px crop (a 128 top-left crop concentrates the
   small payloads into a larger fraction of the input — worth trying before giving up).

**Reporting rule:** if the small families remain undetectable, that is a *result* — LSB
detection has an information floor and ~38 bytes in a 786 KB image is below it. Report it as
a measured limitation with the bpp figures from `reports/payload_extent.md`. Do not tune
against the test set to make it disappear.

### 1.4 ⏳ Align `fusion.py` with the tiled scoring — **highest-priority correctness item**
`app/ensemble/fusion.py:95` calls `center_crop_np(rgb_np, img_size)`. It therefore:
- ignores the checkpoint's `crop_mode`, and
- discards **100% of the payload** for `ethereum`, `url_ip` and `powershell`
  (`reports/payload_extent.md`) — ~60% of the positive class.

The ensemble is blind in exactly the way the spatial branch was just fixed not to be.

**Fix:** have fusion call `predict_spatial_dl(img_np, tiled=True)` instead of
re-implementing preprocessing. Duplicated preprocessing is *how* the two paths drifted;
removing the duplication is the fix, not patching the second copy.

Then add a regression test that fails on the current code: an `ethereum`-style
top-row-embedded image must not produce an identical fusion score to its cover.

Also review `app/jpeg_dl/predict.py:19`, which still imports `center_crop_np`. For the JPEG
branch a centre crop is defensible — DCT blocks are position-independent — but it should be
an explicit written decision, not an inherited default.

### 1.5 🔒 Point Grad-CAM at the tile that produced the score
Blocked on 1.4. The score is now `max` over tiles, so a heatmap of a fixed crop can explain
a *different* tile than the one that triggered the verdict. Return the `argmax` tile's
overlay and include its coordinates in the response.

---

## §2 — Test suite

### 2.1 ⏳ Full `pytest` run (after training finishes, not during)
```bash
python -m pytest -v --tb=short 2>&1 | tee logs/pytest_full.log
```
Deferred deliberately: training holds the GPU and all four dataloader workers, so a run now
would measure contention and could OOM the training process.

Specifically verify:
- `test_rs_analysis_payload_estimation` — should now pass (RS sign fix, PROGRESS.md finding 11)
- `tests/test_api.py`, `tests/test_ensemble_explain.py` — rewritten under finding 12
- `tests/test_build_manifests.py` — new, pins the payload mapping and shared cover-ID namespace
- The 8 new crop/tile tests in `tests/test_spatial_dl.py`
- `test_require_weights_is_not_bypassed_by_the_model_cache` — **will now skip**, because a real
  checkpoint exists and the test guards on its absence. Confirm it *skips* rather than fails,
  and note that this path is no longer covered.

### 2.2 ⏳ Record the result honestly
Write pass/fail/skip counts into `PROGRESS.md`. **List every skip and why** — a skipped test
is not a passing test, and the pre-existing skips are all guarded on manifests or checkpoints
that now exist, so several will change state.

---

## §3 — Spatial DL evaluation

🔒 All of §3 is blocked on §1.1 producing a checkpoint that clears 1.2.

### 3.1 Matched set
```bash
python -m app.spatial_dl.eval --test_manifest data/processed/manifest_test.csv \
    --model_path models/spatial_srnet.pt --set_name "Matched (plain)"
```

### 3.2 Mismatched sets — the generalisation result
```bash
python -m app.spatial_dl.eval --test_manifest data/processed/manifest_test_b64.csv
python -m app.spatial_dl.eval --test_manifest data/processed/manifest_test_zip.csv
```
Expect degradation, and report it rather than burying it. The b64/zip sets differ in measured
payload density (0.1546 / 0.0723 bpp vs 0.1151 matched), so part of any gap is payload size,
not encoding mismatch — say which, or the conclusion is unsupported.

### 3.3 Tiled vs single-crop, on the same checkpoint
```bash
python -m app.spatial_dl.eval --test_manifest data/processed/manifest_test.csv --single_crop
```
This is the quantitative justification for the tiling design. Expect tiled to raise both TPR
**and** FPR — a clean image gets one chance to trip the threshold per tile. Report both,
plus `P_E`, which is the imbalance-robust number that makes the two comparable.

### 3.4 Read the per-family table before writing any conclusion
`ethereum` and `url_ip` are ~38 bytes in row 0. If they score near chance, that is the
information floor, not a bug — cross-reference `reports/payload_extent.md` in the report text
so a reader can check the reasoning.

---

## §4 — Classical benchmark: settle the withdrawn claim

### 4.1 ⏳ Re-run against the corrected manifests
```bash
python -m app.classical.benchmark
```
CPU-only, so it can run alongside training if it is niced — but it is not urgent.

This settles the question `PROGRESS.md` currently leaves open. Both the old TPR figures
(0.04% / 2.16% / 3.24%) **and** the old argument against them are withdrawn: the "~0.489 bpp
so RS should be near-perfect" reasoning collapsed when the real mean turned out to be
**0.114 bpp** image-wide, and ~0.0002 bpp for the two smallest families.

### 4.2 ⏳ Report per-family, never a single aggregate
An aggregate over families spanning 38 bytes to 29 KB is not a meaningful number. `js` and
`html_js` sit near ~0.5 bpp *inside the top-left crop* — classical RS should do reasonably
there, and if it does not, look at `_variation()` and the root-selection rule before
concluding blindness.

### 4.3 🔒 Then decide whether the deep branch is actually justified
Blocked on 4.1 and §3. If classical detectors match the deep branch on the large families and
both fail on the small ones, the honest conclusion is that the deep branch adds little **on
this dataset** — and saying so is a stronger result than a fabricated win. The luma-mixing
argument is theoretically sound but is not evidence.

---

## §5 — Ensemble evaluation

🔒 Blocked on §1.4 (fusion must stop centre-cropping first — metrics from the current code
would measure a bug) and on a checkpoint.

- 5.1 Full-system harness: P_E, F1, ROC-AUC, per-image CSV, mean latency
- 5.2 Confirm degraded mode: with `jpeg_dl` untrained, fusion must **exclude** it and
      renormalise, so `confidence` stays a weighted mean on `[0,1]`
- 5.3 Compare fusion against the best single branch. **If fusion is worse, report that.**
      A two-branch weighted mean where one branch is uninformative usually is worse

---

## §6 — Final report

🔒 Blocked on §3, §4, §5.

- 6.1 `python -m reports.generate_final_report`
- 6.2 Verify **no fabricated rows** survive: no WOW / S-UNIWARD / HILL / naive-LSB rows
      (this dataset has none), no `100.00%` accuracy literal, no `0.5` AUC placeholder.
      Missing metrics must render as *not measured* (finding 2)
- 6.3 Check §7's provenance map still points every table at its producing function
- 6.4 Add a section for the payload-placement finding. It is the most defensible contribution
      here: a reproducible measurement that the standard centre-crop preprocessing silently
      mislabels ~60% of this dataset's positive class
- 6.5 State the JPEG branch limitation as a limitation (100% PNG dataset, nothing to detect)

---

## §7 — Deployment

- 7.1 ⏳ `docker build -t stegoshield .` — CPU-only image; do not attempt CUDA-in-Docker on a
      4 GB laptop GPU
- 7.2 🔒 `docker run` + check the §5 response contract field-for-field against
      `deployment.md` §9
- 7.3 🔒 `/health` must report `degraded: true` while `jpeg_dl` has no checkpoint
- 7.4 🔒 `/analyze` on `data/samples/` outputs — verify `tiles_scored == 4` for a 512×512
      upload, which is the observable proof that tiling reached production
- 7.5 ⏳ Re-check `/explain/{id}.png` path-traversal hardening from outside the container

---

## §8 — Documentation reconciliation

- 8.1 ⏳ Add a note at the top of `plan.md` stating that its dataset and algorithm
      assumptions (BOSSbase/BOWS2/ALASKA2, WOW/S-UNIWARD/HILL) do not match this project, and
      pointing here. Leave the body intact — it is the original scaffold and rewriting it
      would erase the fact that the scope changed
- 8.2 ⏳ `README.md`: correct the GPU to **RTX 3050 Laptop**, torch to `2.11.0+cu128`, and the
      default batch size to 12 with the throughput-cliff reason
- 8.3 🔒 Document `crop_mode` and `tiled` in the API/usage docs — including the fact that
      `tiles_scored > 1` raises FPR, since an operator tuning the threshold needs to know
- 8.4 ⏳ Delete `reports/final_report.md` if it still contains pre-audit fabricated numbers and
      regeneration is not imminent. A wrong report in the repo is worse than no report

---

## §9 — Phase-wise verification pass (the closing gate)

⏳ Run last. Walk Phases 0–7 of `PROGRESS.md` and, for each, name the **artifact in the repo**
that proves it — a report file, a JSON, a test name, a log. Any phase whose evidence is prose
gets demoted from ✅ Verified to 🔄 Code complete. That distinction is the whole point of the
status table and is what the 2026-08-27 audit found had been eroded.

Specifically re-check the claims most likely to have gone stale during this session:
- Every Phase status line matches an artifact that exists **now**
- No withdrawn number has crept back in (0.489 bpp, 100.00% accuracy, the three old TPRs)
- Every "measured" claim names the command that measured it

---

## ❓ Open decisions

### ❓ D1 — Google Colab TPU instead of the local GPU?
Raised by the user. **Recommendation: no for the current run, worth it only for a 512px
experiment.**

- The local run is already going at ~15 min/epoch, ≈ 7.5 h for 30 epochs unattended. Colab
  cannot start until the dataset is uploaded, and `archive (1)/` is 44,000 PNGs — the upload
  alone is likely to exceed the training time, and Google Drive is slow with tens of thousands
  of small files (mount latency dominates, not bandwidth). **Measure the directory size before
  deciding; that number decides it.**
- TPU specifically is the wrong accelerator here. `torch_xla` needs static shapes and a
  different training loop; SRNet's residual stack with AMP would need porting and re-debugging.
  A Colab **T4/L4 GPU** is the drop-in option — `--batch_size 32+` with 16 GB VRAM, no code
  change, and it escapes the 1.5 GB throughput cliff entirely.
- Colab sessions disconnect. Any Colab run needs checkpoint-resume first; `train.py` saves a
  full checkpoint (including `optimizer_state_dict`) but has **no `--resume` flag**. That is a
  prerequisite, not a detail.
- **The case where Colab clearly wins:** 512px training, which is 207 min/epoch locally
  (≈ 4 days for 30 epochs) and therefore infeasible. If 256px results are weak on the large
  families, a 512px Colab GPU run is the right next experiment — the full-resolution image
  contains ~4× the payload evidence.

**Decision:** finish the local 256px run first. It costs nothing extra and produces the
baseline against which any Colab run would be compared. Revisit only if §1.3 escalation is
exhausted.

### ❓ D2 — Threshold: leave at 0.5?
Tiling raises FPR by construction. Once §3.1 has a real ROC curve, pick the threshold from it
(e.g. the point at 1% FPR) rather than keeping 0.5 by default — and report *both*, so the
choice is visible rather than baked in.

### ❓ D3 — Is 4,000 training covers enough?
The sanity check passes (≥ 1,000) but 4,000 covers × 1 crop is small for 1.39 M parameters.
If §1.3 step 1 shows the model *can* overfit but validation will not follow, the answer is
data, and the cheap fix is multiple random crops per cover per epoch rather than a bigger
network.

---

## Dependency order — the short version

```
§1.1 training (running)
  ├─> §1.2 checkpoint sanity ──> §3 spatial eval ──┐
  │                                                 ├─> §6 final report ──> §9 verification
  ├─> §1.4 fusion crop fix ──> §5 ensemble eval ───┘
  └─> §2 pytest (after training releases the GPU)

§4 classical benchmark   — CPU-only, independent, can start any time
§7 docker                — independent of the checkpoint except 7.3/7.4
§8 docs                  — independent
```

Two things can be done **right now** without waiting on the GPU: **§4.1** (classical
benchmark, CPU-only) and **§8.1/§8.2** (documentation corrections). Everything else waits on
training, and starting a second GPU process would slow the run it is waiting for.

