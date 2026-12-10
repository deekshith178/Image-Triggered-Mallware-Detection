# StegoShield: Project Report

Image steganography detection, payload triage and explainability.
Report date: 29 October 2026. Branch `improve-reliability`.

Every number below comes from the project's own measurements (`PROGRESS.md`, `reports/`, `docs/`). Where something
was not measured or not verified, the report says so.

---

## 1. Summary

StegoShield checks an uploaded image for hidden data. It combines classical statistical tests, a deep residual
network (SRNet) and JPEG-specific detectors, and turns their scores into one of three answers: **STEGO DETECTED**,
**NO STEGO DETECTED** or **UNCERTAIN**. For hidden text it can also recover the payload, classify it (PowerShell,
JavaScript, HTML, crypto address, URL/IP), map it to MITRE ATT&CK techniques without ever running it, and produce a
cleaned copy of the image. A web dashboard and a REST API expose all of this, with downloadable reports.

Main outcomes:

- On the project's held-out PNG test set, the deployed system raised no false alarm on 1,980 clean images and missed
  1 of 5,940 stego images (de-leaked test set).
- On clean images from other sources, the early system raised false alarms on 12.2% of them. A policy change cut that
  to 1 in 897, at the price of more UNCERTAIN answers (15.1%).
- JPEG detection works only in a narrow scope and is deliberately limited to "clear" or "unsure", never "flag".
- The evaluation found and recorded problems in the dataset itself (leaked near-duplicates, label-correlated
  metadata). These are reported openly, not hidden.

## 2. Problem and scope

Steganography hides data inside ordinary-looking files. In malware ("stegomalware") the hidden part is often a script
or a download address that a loader pulls out of an image. The goal is to answer three questions:

1. Is something hidden?
2. If so, what is it and how dangerous is it?
3. Can the image be made safe?

**Scope.** Spatial least-significant-bit (LSB) replacement in RGB PNG images, with script and reconnaissance payloads
in five families: `js`, `html_js`, `powershell`, `ethereum`, `url_ip`. Plain, base64-encoded and zip-compressed
payload variants are tested. JPEG support is an extension with a separately measured, narrower scope (section 7).

**Out of scope.** Payload execution (never done), exploits against image parsers, and embedding methods the system was
not tested against.

## 3. Data

| Item | Detail |
|---|---|
| Main set | 44,000 distinct PNG images, 512 x 512 RGB; clean covers plus stego versions |
| Held-out test | 8,000 images per test set (2,000 clean, 6,000 stego), three sets: plain, base64 (`test_b64`), zip (`test_zip`) |
| Splits | Grouped by cover so every stego version of a cover stays in one split |
| External clean sets | NINJA covers (897 JPEGs decoded to PNG), COCO val2017 and DIV2K (1,200 images, split into fit and check halves) |
| JPEG data | ALASKA (grayscale, quality 75) and ALASKA2 (colour, quality 75/90/95; 75,000 images per folder) |

**Data audit (22 October).** A split-hygiene check over all 44,000 images found 2 pixel-identical covers shared
between splits and 23 confirmed near-duplicate cover pairs (20 test covers leaked into train or validation). It also
found 151 stego images in `test_b64` / `test_zip` whose payload overflowed into bit plane 1. Labels and manifests were
left unchanged; the evaluation tools now report results with and without the leaked covers, and the de-leaked numbers
are the headline. Clean covers also differ from stego images in format details (clean files are RGBA with metadata,
stego files are plain RGB), which a model could exploit; this is documented as a confounder.

## 4. System design

```
upload -> validation -> [classical | SRNet (tiled) | JPEG detectors | payload check]
       -> fusion -> decision policy -> verdict + reasons -> report, Grad-CAM, threat analysis
```

| Part | What it does |
|---|---|
| Classical branch | Chi-square, RS analysis and Sample Pair analysis on the luma plane |
| SRNet branch | 12-layer residual network on RGB tiles; the image score is the highest tile score; near-uniform tiles are skipped |
| Payload-structure check | Looks for readable framed text in the LSB stream (evidence score E; E >= 5 flags) |
| JPEG branch | DCTR features with a linear classifier, plus an EfficientNet CNN; both gated by per-quality validation |
| Fusion | Weighted score: SRNet 0.6, classical 0.4 |
| Decision policy | Thresholds, abstention rules and reason codes (current policy `abstain-v4`) |
| Explainability | Grad-CAM heatmap with a movable tile, plus an experimental whole-image region map |
| Threat analysis | Static payload extraction, decoding layers, content type, capabilities, ATT&CK IDs, defanged indicators |
| Disarm | Clears the LSB plane and verifies the payload is gone before returning the image |
| Interfaces | FastAPI (`/analyze`, `/disarm`, `/localize`, `/explain/tile`, `/reports/...`, `/health`, `/ready`) and a web dashboard that also installs as a mobile app |

**Safety rules built in.** Uploads are size- and type-checked (20 MB cap), checkpoints are loaded with a restricted
unpickler, analyses run one at a time behind a model lock, and recovered payload text is never shown, logged or saved.
(Windows Defender flagged payload text written during development, which led to that rule.)

## 5. The decision policy

Raw scores are not probabilities, so the system is allowed to say "unsure". Rules run in this order:

1. **Payload rule.** Readable hidden text with E >= 5 gives STEGO DETECTED.
2. **Abstain** (UNCERTAIN, with a reason shown to the user) when the score is borderline, a required detector is
   missing, a score is not a number, the input is unsupported (under 256 px, JPEG outside scope, or detected
   nearest-neighbour upscaling), or the policy does not match the loaded model.
3. **Score band.** Below the lower threshold gives NO STEGO DETECTED; at or above the upper gives STEGO DETECTED.

`abstain-v3` added a rule that a high score alone, with no payload evidence, is UNCERTAIN, because the score band was
the source of the false alarms on outside images. `abstain-v4` added a JPEG rule that can say NO STEGO DETECTED or
UNCERTAIN for grayscale quality-75 JPEGs, never STEGO.

## 6. Results (PNG, the main scope)

| Measurement | Result | Source |
|---|---|---|
| Deployed system, de-leaked test | 0 false alarms in 1,980 clean; 1 miss in 5,940 stego | split-hygiene re-score |
| Payload extraction (held-out test, v1) | 99.92% recovered; payload family right for 99.90%; 0 of 2,000 clean images produced a payload | threat evaluation |
| Disarm | 0 of 6,000 payloads left; image quality 53.1 dB PSNR on average | threat evaluation |
| After disarm | 100 of 100 sampled stego images re-analysed as clean | threat evaluation |
| SRNet (run2) | Test AUC 0.740: strong on `js` / `html_js` (0.99 / 1.0), near chance on `ethereum` / `url_ip` (0.49) | sampled test |
| Robust SRNet (second model) | Test AUC 0.9999; at threshold 0.5: false-alarm rate 0.25%, detection 99.0%. Not part of the verdict | local evaluation |
| Classical tests | Only RS analysis carries signal, and only for large scripts. Chi-square is saturated; SPA is uninformative here | full-split benchmark |

**Outside images (the honest check).** The 897 NINJA clean covers were scored by the deployed system:

| Policy | False STEGO | UNCERTAIN |
|---|---|---|
| Before `abstain-v3` | 109 of 897 (12.2%) | 27 |
| After `abstain-v3` | 1 of 897 | 135 (15.1%) |

The remaining false alarm came from the payload rule. The trade-off: fewer false alarms, but 341 of 800 evasion-set
detections moved from STEGO to UNCERTAIN, so a high score alone is now a review flag, not a verdict. The NINJA and
COCO/DIV2K images were used to choose this policy, so they no longer count as untouched tests.

## 7. Results (JPEG)

| Detector | Result |
|---|---|
| DCTR on ALASKA (grayscale, quality 75) | Test AUC 0.923 (0.918-0.928). Miss rate 6.5% at the no-stego line; 0.74% of clean images reach the flag line |
| Independent check of the same rule | 10.6% of clean photos from other sources reach the flag line, so the rule may clear or abstain but never flag |
| EfficientNet CNN v1 (ALASKA2, colour) | Test AUC 0.843 / 0.803 / 0.701 at quality 75 / 90 / 95. The flag gate failed narrowly, so it may only clear or abstain |
| CNN v2 | Training notebook built for Kaggle (full-resolution stem, longer schedule). Runs hit a CUDA error and a RAM problem; both were fixed in code. Result not yet available |

Most camera and web JPEGs use 4:2:0 chroma sampling, which the ALASKA data does not cover, so they stay UNCERTAIN.

## 8. User interface

The dashboard was redesigned in October: a slim top bar replaces the sidebar, the image and its result sit side by
side, and a verdict card shows the score against the actual flag line. Detector rows, the analysis record,
Grad-CAM, thresholds and system status are folded into collapsible sections. Light and dark themes are supported.
Text was shortened throughout; the scores and image facts are unchanged. An installable mobile web app with a share
target also exists. Browser checks covered the empty state, a full analysis, dark/light and phone width.

## 9. Testing and reproducibility

- Last full test-suite run (22 October): **909 passed, 1 skipped** (a test needing a data file not present). Later work
  added tests that were run in subsets; the full suite has not been re-run since.
- Pinned dependencies (`requirements-lock.txt`), checkpoint hashes and dataset provenance in
  `docs/reproducibility.md`. A CI workflow and a Docker image exist, but no CI result is recorded and the Docker
  build has not been executed.
- Training notebooks for Colab and Kaggle are generated from the project code, with tests that check they stay in
  sync.

## 10. Limitations

- **Narrow training distribution.** The detectors were trained on one dataset of LSB payloads. The dataset's covers
  have properties (transparent black rows, metadata differences) that may help the models more than real photographs
  would.
- **Small payloads.** No classical test finds `ethereum`, `url_ip` or `powershell` payloads. The first SRNet misses them
  too; only the robust SRNet and the payload rule cover them.
- **Upscaled images.** Nearest-neighbour upscaling raises false alarms (the robust SRNet: 20% at 2x). The system
  abstains on detected upscaling, but bicubic upscaling is not caught.
- **A clean result is not proof.** Other embedding methods, encrypted or scattered payloads and recompressed images
  are not reliably detected.
- **JPEG** works only in the narrow scope above. The CNN v2 result is pending.
- **Tuning data.** Policy choices used the NINJA and COCO/DIV2K images, so a further change needs new independent
  images.
- **Not verified:** a Docker build/run, CI, GPU speed of the v2 JPEG network, and the visual look of the Grad-CAM and
  region panels after the redesign.

## 11. Future work

1. Finish the CNN v2 run and decide whether JPEG detection can be allowed to flag.
2. Retrain the SRNet with natural-image and upscaled negatives, then promote the robust model through a fresh policy
   fit and a frozen test.
3. Collect new independent clean images (user photos and screenshots) to re-measure false alarms.
4. Cover 4:2:0 JPEGs, the most common real-world format.
5. Run the Docker build and confirm CI.

## 12. Where things are

| Need | Location |
|---|---|
| Running it, setup and tests | `README.md`, `docs/deployment_docker.md` |
| Detailed history and evidence | `PROGRESS.md`, `plan.md`, `reports/` |
| Decision policy | `docs/decision_policy.md` |
| Threat analysis | `docs/threat_model.md` |
| Reports from the app | `docs/analysis_reports.md` |
| JPEG detectors | `docs/jpeg_dctr.md`, `docs/jpeg_cnn.md` |
| Data checks | `docs/reproducibility.md`, `docs/independent_clean.md` |
