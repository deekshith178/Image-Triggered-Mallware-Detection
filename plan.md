# AI-Powered Image-Triggered Malware Detection — Current Plan

Updated 2026-12-27. This is the authoritative worklist, paired with PROGRESS.md.
The former plan1.md worklist is consolidated here; it is no longer required for orientation.

## Scope and acceptance

### Dashboard and release handoff 2026-12-27

- [x] Dashboard v39, six views, account dialogs, responsive navigation, cache alignment and live asset verification. Release checkout passed 41 focused Python tests and 14 Node tests.
- [ ] Publish the reviewed changes, confirm CI including the Pillow audit and rerun release_check in a clean environment with verified external model files.
- [ ] Verify fresh accounts and isolation, consecutive Gmail attachments, scan results and report downloads on the target deployment. Keep JPEG review-only pending user training and independent evaluation.


### StegoShield scope (unchanged)

Detect hidden script/reconnaissance payloads (js, html_js, powershell, ethereum, url_ip)
in RGB PNG images with spatial LSB replacement. Matched plain and mismatched b64/zip
sets share held-out test covers. JPEG scope is currently limited to validated DCTR on
grayscale 512x512 quality-75 ALASKA images, which may return CLEAN or UNCERTAIN only;
the ALASKA2 CNN is not installed. BOSSbase/WOW tasks in the historical scaffold below
are not current completion criteria. Never substitute synthetic smoke data for real results.

## Worklist in dependency order

### Release priorities (2026-12-11)

- [ ] Verify all three Linux CI jobs on the release commit in `deekshith178/Image-Triggered-Mallware-Detection`.
- [ ] Run the Docker image with the intended model and policy mounted. Compose configuration and the Windows in-process real-weight API smoke passed. Docker Desktop's Linux engine returned HTTP 500, and `wsl --list --verbose` reports WSL is not installed. Restore a working Linux Docker engine, then verify container UID, readiness with and without the checkpoint, real PNG verdicts and reports.
- [ ] Validate the release policy against representative, untouched in-scope inputs. Record false STEGO, missed detections and UNCERTAIN rates separately. Capture latency, throughput, and memory at the intended concurrency, including behavior when a required model is missing or fails to load.
- [ ] Prepare reproducible release evidence: record the commit, image, checkpoint and policy identifiers, test and benchmark results, and a deployment/rollback procedure. Confirm applicable code, dataset and model distribution terms before distributing release artifacts.
- [ ] If network-facing operation is authorized later, add and verify TLS, authentication, request/rate and concurrency limits, per-user report access and retention, and monitoring. Public deployment remains outside the approved scope.

### Existing project work

- [x] Compare `final report 1/final mp.docx` against project evidence and list factual conflicts (2026-12-10); findings recorded in PROGRESS.md.
- [ ] Correct remaining factual claims, literature references, and report-wide structure using `BTech_Final_Report_Sample__1___1_` as the structural authority; preserve supported measures and label limitations. The current project comparison and Word recovery status are recorded in PROGRESS.md.
- [x] Create `BTech_Final_Report_Sample__1___1_/StegoShield_Final_Report.tex` using the supplied VTU class/title-page/preamble and preserving report text/tables/figures; source structure and asset links checked (2026-12-10). PDF compilation remains pending; the local editor uses Tectonic, which is incompatible with the legacy pdfTeX VTU class without more class changes.

- [x] Enhance StegoShield dashboard styling and restore missing interaction script; API tests 12 passed and browser upload/analysis/reset plus mobile layout verified (2026-09-24). Export delivery and trained heatmaps remain unverified; see PROGRESS.md.

- [x] Create self-contained StegoShield_Colab_TPU.ipynb with Drive dataset import, TPU training and resume; updated with stabilized lr=1e-4, gradient clipping, and RUN_NAME=run2. 2026-10-15: best epoch/LR schedule/early stop now use val ROC-AUC; torch_xla pin relaxed (generator `tools/build_colab_notebook.py`).
- [x] Run run2 on Colab TPU; copy checkpoint + history to `models/` (epoch 4, sha256 e10dbbaa…, verified 2026-10-15). Sampled test eval done (`reports/evaluation_run2/srnet_test_sample200/`).
- [x] Stegomalware analysis (2026-10-17): payload extraction + static threat triage (ATT&CK, defanged IOCs) in `/analyze`, `/disarm`, report and dashboard. Test (held-out, v1): extraction 99.92%, family 99.90%, 0/2,000 clean false, disarm 0/6,000 left. See PROGRESS.md.
- [x] Colab models trained and evaluated locally (2026-10-17): robust SRNet test AUC 0.9999 vs run2 0.740; at 0.5 clean FPR 0.25%, TPR 99.0%; upscaled x2 FPR 20% nearest / 4% bicubic. Report-only. See PROGRESS.md.
- [x] Promotion check of robust SRNet (2026-10-17): NOT switched. Candidate (val threshold 0.3193) on test: FPR 0.45% vs 0% (payload rule on), 98.9% vs 54.6% detection with the rule off, 99–100% vs 39–52% on evasion variants; upscaled false STEGO 3.5–7% vs 0%. See PROGRESS.md.
- [x] UNCERTAIN-only secondary trigger implemented and validated (2026-10-17), shipped OFF: pre-set val budget 1% gave 5.45% clean withheld on test; it cut evasion misses 414/800 -> 3/800 with no STEGO added. See PROGRESS.md and docs/decision_policy.md section 9.
- [x] Split-hygiene audit (2026-10-22): `tools/audit_split_hygiene.py` on all 44,000 images -> FAIL: 23 confirmed cross-split near-duplicate covers (2 pixel-identical; 20 test covers leak into train/val), 151 test_b64/test_zip stego images using bit planes 0+1. Deployed test result unchanged without the leaked covers (FPR 0/1,980, FNR 1/5,940). 20 tests. `reports/split_hygiene/`, docs/reproducibility.md §3.
- [x] Exclusion list (user decision 2026-10-22): `data/split_exclusions.json` + `app/evaluation/exclusions.py`; `evaluate.py`, `tools/compare_decision_policies.py`, `tools/evaluate_decision_policy.py` report all / deleaked (headline) / deleaked_bit0_scope / two_plane_stego. The 151 two-plane images stay positives, reported separately. Manifests and labels unchanged. Deployed-policy numbers on test, test_b64 and test_zip in PROGRESS.md and `reports/split_hygiene/deployed_*.json`.
- [x] Dashboard refresh (2026-10-24): "What decided this" meter replaces the misleading combined-signal headline, tinted verdict banner + icon, clutter removed, report-only models in a collapsed section; text under 12px 55 → 0 and contrast failures 32 → 0 (browser audit); `/static` no-cache + `?v=18` assets. Verdict logic unchanged. See PROGRESS.md.
- [x] Display-only DCTR JPEG detector on NINJA (2026-10-22): `app/jpeg_dl/dctr.py`, `dctr_detector.py`, `tools/train_jpeg_dctr.py`; source-grouped splits, model and threshold chosen on val. Test AUC 0.661 [0.635–0.691], P_E 0.367, FPR 27.7%, TPR 54.2%; per method/QF in `docs/jpeg_dctr.md`. Shown in `report_only_models.jpeg_dctr` and the dashboard; never fused, and JPEG verdicts stay UNCERTAIN.
- [ ] Optional: a new pre-registered DCTR run with a wider C grid (val AUC still rising at C = 1), GFR features or an FLD ensemble; JPEG-coefficient access (needs approval for `jpeglib`/`jpegio`) to check whether NINJA changes chroma.
- [x] Independent clean-image false-alarm set, NINJA covers (2026-10-22): all 897 covers decoded and analysed as PNG by the deployed system. **109 false alarms = 12.2%** [10.2–14.5%] versus 0% on the own test split: 60 driven by the classical STEGO vote, 48 by SRNet ≥ 0.82, 1 by the payload rule; Websites 24.4%, WhatsApp 15.5%. `docs/independent_clean.md`, `tools/evaluate_independent_clean.py`.
- [x] Independent-image false alarms reduced (2026-10-22): policy **abstain-v3** (`band_decides_stego=false`, reason `band_only_evidence`) chosen on separate COCO val2017 + DIV2K fit/val halves (val false STEGO 319 -> 0 of 1,200); frozen check: NINJA covers 109 -> 1 false STEGO (UNCERTAIN 27 -> 135), project test de-leaked unchanged (0 false STEGO, 1 missed), evasion 341 STEGO -> UNCERTAIN. `docs/decision_policy.md` §10.
- [ ] Optional: recover decisive answers for independent clean images (15–27% UNCERTAIN now), e.g. retrain SRNet with natural-image negatives and fix the classical branch's false STEGO votes on photos; validate on new independent images (NINJA and COCO/DIV2K val are now seen).
- [ ] Optional: more independent clean images (user screenshots/photos) with `tools/evaluate_independent_clean.py --folder data/raw/independent_clean`.
- [ ] (superseded by the item above) Independent clean-image false-alarm set (photos/screenshots not from this dataset) through the deployed policy; needs user-supplied images or an approved download.
- [ ] Decide: enable the trigger at t = 0.5295 (test-informed; 0.45% clean withheld on test), or retrain the robust model with upscaled/clean-tail negatives and refit on val.
- [ ] Full-split SRNet and ensemble eval of run2 via `evaluate.py` (~4 h CPU per split).
- [x] Decide run3 family set: js, html_js, powershell (user, 2026-10-15). Notebook regenerated (batch 64, lr patience 4, per-epoch snapshots, train-eval BN check).
- [x] Payload-structure branch (`prefix_lsb_text`) in API + dashboard as a non-fused verdict override, E ≥ 5 (2026-10-16; 342 passed). Dashboard rendering not visually verified (hidden pane).
- [x] Transparent analysis workflow + downloadable reports (2026-10-16): `app/reports.py`; `POST /analyze` adds `analysis_id`/`input` (SHA-256)/`assessment`/`report`; `GET /reports/{id}.html|json`, stateless `POST /report`; 20 MB upload limit, content-type/file-name checks, path redaction, in-memory records + Grad-CAM files expire after 1 h. Dashboard: STEGO DETECTED / NO STEGO DETECTED / UNCERTAIN, progress, error + retry, thresholds & limitations, report download (`app/static/analysis-view.js`, SW v4). Docs `docs/analysis_reports.md`; 64 new tests. Browser-checked desktop + mobile (UNCERTAIN via a test shim only).
- [x] Movable Grad-CAM tile (2026-10-16): drag/tap/arrow keys move the dashed box over the image; `POST /explain/tile` returns Grad-CAM + window score for that position (reproduces the scored tile; nothing stored; verdict unchanged). SW v5; 21 new tests (427 passed). Browser-checked drag on desktop and mobile; visible non-empty maps only checked via the API on a real stego image.
- [x] Horizontal detector cards (2026-10-16): results panel shows detectors side by side (2 per row on phones/split desktop, 4 when the panel is ≥ 560 px), facts as label | value rows; SW v6; 428 passed; browser-checked at 375/900/1440 px.
- [x] Input | result side by side with "How this result was reached" full width below (2026-10-16): two columns down to 600 px, 4 detector cards in the full-width panel; SW v7; 429 passed; browser-checked at 375/900/1440 px.
- [x] Reproducibility, security and deployment hardening (2026-10-16):
  - CI in `.github/workflows/ci.yml`: tests, dependency audit, Docker build + smoke. A passing Linux run for the release has not been confirmed.
  - pytest markers `requires_dataset`/`requires_checkpoint`/`requires_node`, with `-rs` skip reasons.
  - `requirements-lock.txt`; pip-audit clean; `tools/check_repo_hygiene.py`; `.gitignore` now excludes `dataset/`, `*.zip` and Grad-CAM output.
  - API: env config (`app/config.py`, `.env.example`, no secrets); CORS off by default (was `*` + credentials); streamed upload cap incl. chunked bodies; security headers; restricted checkpoint unpickling (`app/checkpoints.py`); analyses off the event loop behind a model lock; `GET /ready` (model readiness) vs `/health` (liveness).
  - Docker: CPU Python 3.13 image, non-root, weights mounted rather than baked in, localhost-only compose.
  - Docs: `docs/reproducibility.md`, `docs/deployment_docker.md`, README setup/test/troubleshooting, `models/provenance.json`.
  - Tests: 57 new. Docker build/run still **not executed** (engine not running).
- [x] Experimental suspicious-region localization (2026-10-16):
  - `POST /localize` + dashboard panel "04 Suspicious regions", both optional and separate from the verdict. It returns per-tile spatial scores (these match the analysis tile scores) and one whole-image Grad-CAM map: unnormalised tile maps on the original grid, max where tiles overlap, normalised per image. Overlay with opacity, legend, side-by-side original and tile-score table.
  - Errors: 503 without a checkpoint; 422 for an unsupported architecture or more than `STEGOSHIELD_LOCALIZE_MAX_TILES` (64) tiles.
  - Code: `app/explain/localization.py`, `GradCAM.raw_cams`. Docs: `docs/localization.md`. 56 new tests. SW v8.
  - Measured: CPU overhead and a dataset-specific mask comparison in `reports/localization/`. The service reports localization as qualitative only. See PROGRESS.md.
- [x] Final-verdict decision policy with uncertainty / abstention (2026-10-16):
  - `app/ensemble/decision_policy.py` sets the API `verdict` and returns a `decision` block. Order: payload rule, then abstention, then score band. Reason codes: `borderline_score`, `detector_unavailable`, `non_finite_score`, `unsupported_input` (JPEG, < 256 px), `policy_not_validated` (checkpoint SHA mismatch). `decision.legacy` keeps the old verdict.
  - Thresholds are class-conditional with a conformal (n+1) correction, fitted on **val only** (`select_abstention_thresholds`, `tools/evaluate_decision_policy.py`). Shipped `models/decision_policy.json` ("abstain-v2" since 2026-10-16): policy fit, α = 0.001, β = 0.05, threshold 0.4913 (kept above the conformal minimum 0.475, docs §8), SRNet max over non-uniform tiles, no uncertainty region in scope. `STEGOSHIELD_DECISION_POLICY_FILE` selects the file; without one, the built-in 0.55 / 0.35 band plus abstention applies.
  - Measured on the full test split (8,000): the same 0 FP / 1 FN as legacy, coverage 95.9% → 100% (326 clean UNCERTAIN → correct CLEAN). Payload check failed: legacy FNR 42.9% vs 0% (abstains). Calibration: fused confidence ECE 0.32 raw.
  - Dashboard "Why this result is uncertain" / "Cautions" / Decision policy block (SW v10); report section "Decision policy and uncertainty"; `/health` `decision_policy`. Isotonic calibrator reload bug fixed.
  - Docs: `docs/decision_policy.md`. 87 new tests (629 passed). Browser-checked, including a real UNCERTAIN (128 px crop) and mobile.
- [ ] Re-fit the decision policy whenever the spatial checkpoint changes (e.g. run3): both `tools/extract_decision_components.py` parts on val and test, then `tools/evaluate_decision_policy.py --write_policy models/decision_policy.json`. Until then band verdicts abstain with `policy_not_validated`. After a re-fit, also re-check upscaled val copies with `tools/evaluate_near_uniform_tiles.py` before lowering the threshold (the conformal minimum 0.475 was rejected for that reason, docs §8).
- [x] Upscaled-input check as `unsupported_input` (2026-10-16): `app/ensemble/resampling.py`, policy fields `abstain_on_resampled_input` / `resampling_threshold` = 0.91 (val only). False flags 0/8,000 val and 0/8,000 test; nearest ×2/×3 and bilinear ×2 copies 99.8–100% flagged; bicubic/Lanczos/non-integer nearest not detected. Robustness nearest ×2 copies 800/800 flagged. 58 tests; 687 passed. `reports/resampling_check/`, docs §7.
- [x] Near-uniform tiles skipped in SRNet max-over-tiles (2026-10-16): tiles >= 95% one colour (val-chosen) are scored but cannot win; all-uniform image -> spatial `not_applicable`, policy `unsupported_input` (`uniform_tiles`). Val re-fit minimum 0.475 rejected (32-33/200 upscaled val copies STEGO); shipped policy "abstain-v2" keeps 0.4913: val FPR 1 -> 0/2,000; test unchanged (FPR 0/2,000, FNR 1/6,000, all 8,000 verdicts identical); upscaled test clean copies STEGO 0-1 -> 0/200 (SRNet >= 0.81 41 -> 0). 27 tests. `reports/near_uniform_tiles/`, docs/decision_policy.md §8.
- [ ] Optional: remove the flat-background bias at its source (SRNet retraining with flat/transparent-background augmentation); the margin on upscaled copies is only ~0.007-0.01.
- [ ] Optional: shared report store if running multiple workers; authentication/rate limiting if exposed beyond localhost; choose a code LICENSE and confirm the dataset licence with its owner (both unknown, `docs/reproducibility.md` §3).
- [ ] Confirm GitHub Actions passes tests, dependency audit, and Docker on Linux. The workflow triggers on a push to `main`, a pull request, or manual dispatch.
- [ ] Optional: run3 on Colab TPU (`srnet-tpu-256-run3`), for training stability only, since the payload branch already covers small payloads; copy the best `spatial_srnet.pt` + history; compare with run2 on the same test sample via `evaluate.py` (val AUCs are not comparable across runs).
- [x] Run the notebook on a Colab TPU after adding the real dataset ZIP; export the best checkpoint and measured history.
- [x] Restore or train `models/spatial_srnet.pt`. Checkpoint (16.79 MB) and history JSON in place (2026-10-07).
- [x] Calibrate ensemble fusion and multi-channel classical analysis in app/ensemble/fusion.py and app/classical; verified consistent CLEAN (conf ~0.30) and STEGO_DETECTED (conf ~0.70) verdicts across test images.
- [x] Audit ensemble + Grad-CAM (2026-10-15): fusion extracted to tested `fuse_scores` (weights/thresholds unchanged), failed/invalid branches excluded with reasons, per-branch contributions in API + dashboard, tile→original coordinate mapping, undersized-image tiling coverage fix, Grad-CAM hook leak fixed, unsupported architectures handled, transparent heatmap overlay with legend/caveat. Docs: `docs/ensemble_explainability.md`; example: `tools/ensemble_explain_example.py` → `reports/ensemble_explain_example/`. Heatmaps from the current run1 checkpoint do not localise payloads (see PROGRESS.md).
- [x] Validate checkpoint metadata: RGB (in_channels=3), img_size=256, crop_mode=topleft, architecture=SRNet, best_epoch=2, val_acc=75.0%, baseline=75.0%.
- [x] Build reproducible evaluation pipeline in app/evaluation/ and evaluate.py; 20 new unit/integration tests passed in tests/test_evaluation_pipeline.py (121 passed overall). Verified comparable evaluation across all 5 detectors on manifest_test.csv (reports/evaluation/evaluation_report.md).
- [x] Resolved (2026-10-15): `archive (1)` is now a junction to `dataset/`, so manifest paths resolve in `D:\stagno mp`.
- [x] Re-run classical benchmark on corrected real manifests. Done 2026-10-15 via `evaluate.py` on full test/test_b64/test_zip (8,000 each) with val-frozen thresholds; per-family results in PROGRESS.md and `reports/evaluation_full/`. `app.classical.benchmark` itself was not run.
- [x] Robustness testing (2026-10-15): `app/robustness/` + `evaluate_robustness.py` (22 transforms on hashed copies of held-out test images, per-copy payload verification, train/val leak and dataset-write guards, PNG/JPEG sections separated, provenance + checkpoint hashes, weakness summary/dashboard); API input validation (`app/image_validation.py`). Docs `docs/robustness_testing.md`, `docs/supported_inputs.md`; 97 new tests pass. Measured: classical 200-cover run `reports/robustness/classical_test_200/`. Dataset container leak found (covers RGBA+metadata, stego RGB) — detectors verified invariant.
- [x] SRNet run2 robustness (2026-10-15, GPU via `.venv-gpu`): 200 covers, same images as the classical run; `reports/robustness/srnet_run2_test_200/`. Weaknesses: location dependence (centre crop html_js AUC 1.0 → 0.49 with payload present; top-left 8 px crop powershell 0.91 → 0.48), clean FPR 0.5% → 28.5% under nearest ×2. Re-run for run3 when available.
- [x] Fix `tests/test_colab_notebook.py` run_epoch cell lookup (2026-10-15): locates `ranking_metrics`/`run_epoch` by name, unpacks the 4-tuple, checks `val_auc`/`val_tpr`/`val_tnr`/`val_prob_std` against sklearn on the masked examples; 3/3 notebook tests pass.
- [x] DCTR detector retrained on ALASKA and installed (2026-10-24): test AUC **0.923** (0.918–0.928), P_E 0.154; J-UNIWARD 0.885, UERD 0.889, nsF5 0.995; display-only, grayscale QF75 scope. `docs/jpeg_dctr.md`, `models/jpeg_dctr_alaska_results.json`.
- [x] JPEG verdict rule, policy **abstain-v4** (2026-10-26): DCTR score decides grayscale QF75 512 px JPEGs, CLEAN below 0.2736, otherwise UNCERTAIN, never STEGO (user choice). ALASKA test once: clean 0.74% above the STEGO line, stego below the no-stego line 6.5% (J-UNIWARD 10.4%); independent COCO/DIV2K clean JPEGs 10.6% above the STEGO line, hence no STEGO. `docs/jpeg_dctr.md`, `docs/decision_policy.md` §11.
- [ ] Optional JPEG expansion: JPEG CNN (EfficientNet-B0, ALASKA2). v1 failed the STEGO gate at every quality. Latest recorded v2 run (2026-11-04) completed 8/18 chunks and produced a resumable checkpoint, with no final test or deployable export. Resume `StegoShield_Kaggle_JPEG_CNN_alaska2_v2.ipynb` and install exported rules with `tools/install_jpeg_cnn.py` only for qualities that pass the independent validation gate. See `docs/jpeg_cnn.md`.
- [ ] ALASKA2 per-quality DCTR (colour, QF 75/90/95): notebook `StegoShield_Colab_JPEG_DCTR_alaska2.ipynb` ready (2026-10-27, reads the Kaggle zip directly). Remaining: user runs it; check the exported model locally; extend the policy's JPEG scope per quality only after its lines are validated.
- [ ] JPEG STEGO verdicts: multi-source DCTR retraining. Notebook `StegoShield_Colab_JPEG_DCTR_multisource.ipynb` prepared and smoke-tested (2026-10-27). Remaining: user uploads BOSSbase + COCO train2017 and runs it; check the model locally; untouched test (COCO test2017 + user photos; false STEGO <= 1%, Wilson upper <= 2%); then refit the policy's JPEG lines.
- [ ] Optional: a stronger JPEG CNN (single-channel SRNet with an nsF5-first curriculum in Colab) to compare with DCTR's 0.923; JPEGNet itself failed (AUC 0.50, could not memorise 32 pairs).
- [ ] JPEG CNN on ALASKA (started 2026-10-22): 18,000 ALASKA 512 grayscale QF75 covers + J-UNIWARD/UERD/nsF5 0.4 bpnzAC (conseal); `StegoShield_Colab_JPEG.ipynb` trains JPEGNet A (plain) vs B (fixed high-pass front end), chooses by val AUC, tests once, exports `jpeg_dl.pt` (`docs/jpeg_cnn_colab.md`). Remaining: finish the download, generate stego, package the zip, user runs Colab, copy `jpeg_dl.pt` into models/ and record the test numbers.
- [x] (superseded) JPEG-domain dataset + DCT detector: ALASKA + conseal approved and used (2026-10-22); DCTR validated (AUC 0.923) and in the verdict for in-scope JPEGs (abstain-v4).
- [x] Fix `ThresholdOptimizer` target_fpr fallback (2026-10-15): results carry `target_met`/`min_achievable_fpr`/`note`, FPR ties break to the highest threshold, report flags infeasible targets; 34 tests pass. Chi-square re-run: `reports/evaluation_full/chi_square_test_fixed/` (threshold 1.0, flagged infeasible).
- [x] Sequential (prefix) LSB detectors (2026-10-15): `prefix_lsb_text` (order-aware text test of the leading LSB stream; uses knowledge of embedding order, not general steganalysis) and `sequential_chi_square` (Westfeld sequential PoV) in `app/classical/sequential_lsb.py`, registered in `evaluate.py`; 19 tests in `tests/test_sequential_lsb.py`; per-family CI tool `tools/per_family_ci.py`. Measured with val-frozen thresholds (0% FPR target) on the full splits: `prefix_lsb_text` 100.0% TPR in every family on test, test_b64 and test_zip (0/2,000 FPR, AUC 1.000; val in-sample 5,999/6,000); `sequential_chi_square` 30.0% / 42.5% / 0.1% overall (ethereum and url_ip ≤ 0.2%). Near-perfect because covers have transparent-black top rows; textured-crop diagnostic in `reports/evaluation_full/sequential_lsb_diagnostic/`. Not in the ensemble; weights unchanged. Docs: `docs/sequential_lsb_detector.md`; report: `reports/evaluation_full/sequential_lsb_summary.md`.
- [x] `prefix_lsb_text` is already used as independent payload evidence in the API verdict (2026-10-16). Any future integration into weighted fusion or change to supported encodings is optional and needs separate re-validation.
- [ ] Run `python -m app.spatial_dl.eval` for manifest_test.csv, manifest_test_b64.csv, and manifest_test_zip.csv. Compare `--single_crop` on the same checkpoint; report TPR, FPR, P_E, F1, AUC, majority baseline, and latency. Distinguish encoding changes from payload-size changes.
- [ ] Run `python -m app.ensemble.eval_ensemble`; compare against the best single branch and verify missing weights are excluded and weights renormalize.
- [x] Restore reports/generate_final_report.py with harness-return provenance, missing-input guards, tiled/single-crop runs, and explicit missing measurements. Source files are retained by .gitignore.
- [ ] Produce the measured final report after data and checkpoints are added. The current generated report is an incomplete status artifact, not evaluation evidence.
- [ ] Docker verification requested again (2026-12-11); currently blocked by the Linux Docker engine:
  - Start the Docker Desktop engine, run `docker compose up --build -d`, and run the local container.
  - Check deployment.md section 9 using traceable cover/stego samples.
  - Verify `/health` (200), `/ready` (200 with `models/` mounted, 503 without), `/analyze` and `/analyse`, `tiles_scored=4` for 512 px images, `/explain` traversal protection, and that the container runs as uid 10001.
  - Steps and expected results: `docs/deployment_docker.md`.
  - Public deployment is outside scope.
- [ ] Closing evidence gate: every phase marked verified must cite an existing test result, report, checkpoint, or log. Historical prose alone is not current verification.

## Training and decisions

Historical RTX 3050 Laptop 4 GB measurements favored batch 12; batch 16 caused a
throughput cliff. Re-measure hardware here before assuming those values still apply.
Suggested restored-environment run:
`python -u -m app.spatial_dl.train --epochs 30 --batch_size 12 --patience 5 --num_workers 4 --crop_mode topleft --img_size 256 --arch srnet`.
Do not start a second GPU job if training is actually running.

If validation fails to beat the majority baseline: first deliberately overfit a small
training subset, then test js/html_js families, then ZhuNet, then lr=1e-4, and only then
consider longer training or smaller crops. Inspect each result before proceeding.
Choose any operating threshold on validation data, freeze it, then evaluate on test data;
never select a threshold from the test ROC. Report default and selected thresholds.
User selected Colab TPU training. Use StegoShield_Colab_TPU.ipynb at 256px first; it includes epoch-boundary resume and uses one TPU device. Measure actual throughput before a 512px experiment.
Do not claim that near-chance small-payload performance proves an information-theoretic limit.

## Historical scaffold (superseded)

The original plan is preserved below for scope history only.

# StegoShield — Project Workflow Plan

**Adaptive Steganography Detection System with REST API**
*Rescoped from AI-Shield: focused, buildable, honestly evaluated*

---

## 1. Project Goal

Build and evaluate a multi-technique steganography detector that:
- Detects classical LSB steganography using statistical methods
- Detects modern adaptive steganography (WOW, S-UNIWARD, HILL) using deep learning
- Detects JPEG-domain steganography (JSteg/F5-style) using DCT-based analysis
- Combines all signals into a single verdict with confidence + explanation
- Is exposed via a REST API with basic explainability (Grad-CAM / p-values)

**Explicit non-goals** (do not attempt, do not claim):
- No TEE/SGX hardware attestation
- No federated learning
- No mobile SDK / WhatsApp integration
- No malware execution/exploitation analysis — this system detects *hidden data*, not remote code execution
- No claims of beating all prior work on every metric; report honest, matched and mismatched results

---

## 2. High-Level Architecture

```
                    ┌─────────────────────────┐
                    │   Input Image (API)     │
                    └────────────┬────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
   ┌─────────────────┐ ┌──────────────────┐ ┌──────────────────┐
   │ Classical Branch │ │  Spatial DL      │ │  JPEG/DCT Branch │
   │ Chi-square, RS,  │ │  Branch          │ │  (JSteg/F5-style)│
   │ SPA              │ │  (SRNet/Zhu-Net) │ │                  │
   └────────┬─────────┘ └────────┬─────────┘ └────────┬─────────┘
            │                    │                    │
            └────────────────────┼────────────────────┘
                                 ▼
                    ┌─────────────────────────┐
                    │   Ensemble / Router      │
                    │  (weighted vote or       │
                    │   meta-classifier)        │
                    └────────────┬────────────┘
                                 ▼
                    ┌─────────────────────────┐
                    │  Verdict + Confidence +  │
                    │  Grad-CAM / p-value      │
                    └─────────────────────────┘
```

---

## 3. Workflow Phases

### Phase 0 — Setup & Literature Grounding (Week 1)
- [ ] Trim literature survey to steganography/steganalysis-specific papers (drop malware-image-classification papers not related to stego)
- [ ] Set up repo structure, environment (PyTorch, scikit-learn, SciPy, FastAPI)
- [ ] Set up GPU access (Colab/Kaggle T4 or local, if available)
- [ ] Define evaluation protocol upfront: detection error rate, ROC-AUC, matched vs. mismatched testing

**Deliverable:** repo skeleton + trimmed lit review section

---

### Phase 1 — Dataset Preparation (Weeks 1–3)
- [ ] Download **BOSSbase v1.01** (10,000 grayscale 512×512 images) — primary spatial-domain benchmark
- [ ] Download **BOWS2** (~8,000 images) — supplementary/cross-validation set
- [ ] Download **ALASKA2** (Kaggle) — JPEG stego benchmark for the JPEG branch
- [ ] Generate stego versions of cover images using reference implementations:
  - WOW, S-UNIWARD, HILL at payload rates 0.1, 0.2, 0.4 bpp (spatial domain)
  - JSteg / F5 embeddings for the JPEG branch
- [ ] Split into train/val/test (standard steganalysis convention: ~4,000/1,000/5,000 or similar, avoid leakage between cover/stego pairs across splits)
- [ ] Document exact dataset versions/sizes/splits for reproducibility

**Deliverable:** `data/` pipeline scripts + dataset statistics table (this replaces the old unverified dataset table with real numbers)

---

### Phase 2 — Classical Detector Module (Weeks 3–4)
- [ ] Implement Chi-square attack (pair-of-values test)
- [ ] Implement RS (Regular-Singular) analysis
- [ ] Implement Sample Pair Analysis (SPA)
- [ ] Benchmark all three on BOSSbase with naive LSB embedding (sanity check — should perform well here)
- [ ] Benchmark all three on WOW/S-UNIWARD embedded images (expect poor performance — this demonstrates *why* you need the DL branch, which is a legitimate finding to report)

**Deliverable:** `classical/` module + benchmark table (naive LSB vs. adaptive stego detection rates)

---

### Phase 3 — Spatial Deep Learning Detector (Weeks 4–8)
- [ ] Implement SRNet (or Zhu-Net if compute-constrained) in PyTorch
- [ ] Train on BOSSbase cover vs. WOW-stego (start with single algorithm, single payload rate — get this working first)
- [ ] Validate against published benchmark numbers to sanity-check your implementation
- [ ] Extend training to S-UNIWARD and HILL
- [ ] Extend training across multiple payload rates (0.1/0.2/0.4 bpp)
- [ ] Run matched evaluation (train/test same algorithm) and mismatched evaluation (train on WOW, test on S-UNIWARD, etc.) — report both honestly

**Deliverable:** `spatial_dl/` module + trained weights + matched/mismatched results table

---

### Phase 4 — JPEG/DCT Detector (Weeks 8–10)
- [ ] Implement DCT coefficient histogram analysis (targets JSteg-style tools)
- [ ] Implement or adapt a CNN operating on DCT coefficients (JPEG-domain rich model + CNN, or existing JPEG-SRNet variant)
- [ ] Train/evaluate on ALASKA2

**Deliverable:** `jpeg_dl/` module + evaluation results

---

### Phase 5 — Ensemble & Explainability (Weeks 10–12)
- [ ] Combine classical + spatial DL + JPEG DL outputs into ensemble verdict (start simple: weighted voting; upgrade to a small meta-classifier — e.g., logistic regression or gradient boosting over the three branch outputs — if time permits)
- [ ] Add Grad-CAM visualization for the CNN branch (shows *where* the model thinks the payload is)
- [ ] Add chi-square p-value / RS estimate as a reportable statistic alongside DL confidence
- [ ] Build a small evaluation harness that reports: accuracy, FPR, TPR, F1, AUC-ROC, detection error rate (P_E), separately per algorithm and combined

**Deliverable:** `ensemble/` module + final evaluation report with real, measured numbers

---

### Phase 6 — API Layer (Weeks 12–14)
- [ ] Build FastAPI service: `POST /analyse` — accepts image, returns verdict + confidence + per-branch breakdown + Grad-CAM image (base64 or URL)
- [ ] Add basic request validation, error handling, image format checks
- [ ] Containerize with Docker for reproducible deployment
- [ ] (Optional, if time permits) Minimal frontend — simple HTML/React page to upload an image and see the verdict + heatmap, for demo purposes

**Deliverable:** working API + Dockerfile + short demo script/video

---

### Phase 7 — Evaluation, Writeup, Buffer (Weeks 14–16)
- [ ] Compile final results tables (matched/mismatched, per-algorithm, per-payload-rate)
- [ ] Compare honestly against published SRNet/Zhu-Net numbers from literature — note where you match, where you fall short, and why (dataset size, compute, training time are all legitimate, honest reasons)
- [ ] Write limitations section: does not cover GAN-based/generative stego, does not address execution/exploitation, evaluated on standard benchmarks not real-world messaging-platform images
- [ ] Buffer time for debugging, re-training, report polishing

**Deliverable:** final report + reproducible results

---

## 4. Milestone Summary

| Week | Milestone |
|---|---|
| 1 | Repo + environment ready, lit review trimmed |
| 3 | Datasets prepared with documented stego generation |
| 4 | Classical detectors working, baseline benchmarked |
| 8 | Spatial DL detector trained and evaluated (matched + mismatched) |
| 10 | JPEG/DCT detector working |
| 12 | Ensemble + explainability integrated |
| 14 | API functional, containerized |
| 16 | Final report + demo ready |

---

## 5. Risk Register

| Risk | Mitigation |
|---|---|
| GPU/compute limits slow DL training | Start with smaller image crops (e.g., 256×256), reduce dataset size for iteration, use Colab/Kaggle free tier, only scale up once pipeline is verified working |
| SRNet reference implementation is finicky (no pooling, sensitive to training) | Have Zhu-Net as fallback; both have public PyTorch implementations to reference (not copy wholesale — understand and adapt) |
| Reference stego embedding tools (WOW/S-UNIWARD/HILL) are MATLAB-based | Check for Python ports first (several exist on GitHub); otherwise use Octave as a MATLAB-compatible runtime, or pre-generated stego datasets where available (ALASKA2 already includes multiple algorithms) |
| Running out of time for all 3 branches | Classical + Spatial DL is a complete, defensible project on its own — treat JPEG/DCT branch and ensemble as extensions, not blockers |
| Overclaiming again out of habit | Every claimed number must trace to a script/log you can show in the viva. If you didn't measure it, don't put it in a table. |

---

## 6. What to Say About Scope in Your Report

Be upfront and framed as a *strength*, not an apology:

> "This project narrows scope from an initial broader system concept to a focused, rigorously evaluated steganography detection pipeline covering classical statistical methods, adaptive spatial-domain deep learning detection, and JPEG-domain detection, fused into a single API-accessible system. This scope was chosen to allow genuine implementation and honest empirical evaluation against established academic benchmarks (BOSSbase, BOWS2, ALASKA2), rather than a broader but unvalidated system design."

This is a legitimate and common thing to say in an academic report and reads as maturity, not a weakness.







## 2026-12-26 - Release follow-up
- [x] Add Firebase accounts, personal history, Gmail polling, and release checks.
- [ ] Run the Linux CI suite, Firebase emulator tests, and container smoke test on this revision.
- [ ] Validate the deployed rules and account isolation before public use. Keep JPEG review-only until independent validation.
