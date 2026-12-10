# StegoShield: Viva Q&A sheet

Likely questions, short confident answers, and where in the project to point when the examiner wants to see the
code or the evidence. Grouped so you can skim one section the night before.

> **How to use this.** Read a question aloud, cover the answer, say your own answer, then compare. Numbers in bold
> are the headline figures the examiner is most likely to ask you to defend.

---

## 1. Project idea and scope

**Q. In one line, what does StegoShield do?**
It checks an image for hidden data, says what the hidden content is if it recovers it, maps the hidden content
to malware techniques, and gives back a cleaned copy.

**Q. Who is it for?**
Security teams and researchers who need to screen images that arrive by email, upload or download, before those
images are opened by a user or a loader.

**Q. What exactly is it trained to detect?**
Spatial least-significant-bit (LSB) replacement in RGB PNG images, with script and reconnaissance payloads in five
families: `js`, `html_js`, `powershell`, `ethereum` and `url_ip`, in plain, base64 and zip variants. JPEG detection
is a separate, narrower extension.

**Q. What is **not** in scope?**
Exploits against image parsers, embedding methods we never tested (`WOW`, `S-UNIWARD` at low payload rates on
non-ALASKA JPEGs, chroma embedding), and payload execution — we never run recovered bytes.

**Q. Why three verdicts, not two?**
Because the scores are not probabilities and this is a security tool. "UNCERTAIN" with a reason is honest; forcing
a binary answer when the evidence is weak would be dishonest.

---

## 2. The four detector branches

**Q. Walk me through the branches.**
- **Classical:** chi-square, RS and Sample-Pair analysis. Fast, interpretable; carry weight on large plain scripts.
- **Spatial deep model:** SRNet, a 12-layer residual network, scores 256-pixel RGB tiles and takes the maximum.
- **JPEG:** DCTR features + linear SVM for grayscale QF75, EfficientNet-B0 for colour at QF75/90/95.
- **Payload-structure extractor:** reads the leading LSB bits as a length-framed buffer and tries to decode it as
  text or ZIP.

**Q. Why SRNet and not a plain CNN?**
LSB changes live at the noise floor. Pooling and striding erase them. The residual (`y = x + f(x)`) structure
preserves the early high-frequency features right through to the output.

**Q. Why not use a transformer (ViT)?**
Vision transformers rely on patch tokenisation and large-scale pre-training; neither helps the LSB task. SRNet's
local, residual, un-pooled front end is exactly the right inductive bias for pixel-level noise.

**Q. Why do you tile the image at 256 px and take the maximum tile score?**
Payloads hide in one patch, not all over. The max is where the payload is; the mean would dilute it. We skip
near-uniform tiles so a flat background cannot drive the score up without being real evidence.

**Q. Why do classical tests still matter?**
They are nearly free, interpretable, and on this dataset they still catch large `js` and `html_js` payloads where
the first SRNet is weak. Combining them with SRNet covers more ground than either alone.

**Q. Why DCTR + Linear SVM, not another deep model, for JPEG DCTR?**
DCTR features already live in a space where a linear boundary works, so a kernel SVM or a CNN costs more to serve
without gaining accuracy. The project runs the DCTR SVM as a cheap sanity check beside the CNN.

**Q. Why EfficientNet-B0?**
5 million parameters, scalable, pretrained on ImageNet. Small enough to serve on CPU, big enough to beat DCTR when
trained on ALASKA2.

**Q. What does your payload extractor actually do?**
It reads the LSB bits of pixel (0, 0) outward, tries six channel orders, two bit orders, and three framing headers,
then interprets the recovered bytes as text, ZIP, or binary. If the extracted bytes read as text with evidence
score E >= 5, the decision policy raises the verdict to STEGO DETECTED.

---

## 3. Ensemble fusion and decision policy

**Q. How do you combine the branch scores?**
A weighted sum: SRNet contributes 0.6, classical 0.4. A JPEG rule can replace both when it has permission. Each
branch's contribution (score x weight) is reported, so the dashboard can show "where the number came from".

**Q. Why these weights?**
Chosen so SRNet carries the decision when it is confident but classical can still swing the verdict when SRNet is
borderline. We fixed them before test scoring to avoid tuning on the test set.

**Q. Walk me through your decision policy.**
Rules in order:
1. **Payload rule.** If the extractor recovered readable text (E >= 5), verdict is STEGO DETECTED.
2. **Abstain rules.** Borderline score, missing required branch, non-finite score, unsupported input, or a policy
   that does not match the loaded SRNet -> UNCERTAIN with a reason.
3. **Score band.** Below the clean line -> CLEAN. At or above the stego line -> STEGO DETECTED, unless
   `band_decides_stego=false` (our current setting), in which case a high score alone is UNCERTAIN with reason
   `band_only_evidence`.

**Q. Why can the score band not flag STEGO alone?**
On outside clean images (NINJA), the earlier policy false-alarmed on **12.2%** of them. We measured that, chose
correctness over coverage, and now a high score without payload evidence is treated as "worth a human look"
instead of a verdict.

**Q. How did you pick the thresholds?**
Scored validation images once, chose a lower threshold at the chosen false-alarm rate and an upper at the chosen
miss rate (`app/evaluation/thresholding.py`), froze them before touching the test set. The policy file records the
exact validation counts (`abstain-v4` in `models/decision_policy.json`).

**Q. What are the trade-offs of your abstention policy?**
Fewer false alarms on outside images (109 -> 1 on NINJA) and no new misses on the project test set, but **15.1%**
of outside clean images now land on UNCERTAIN, and **341** evasion-set detections moved from STEGO to UNCERTAIN.
A high score alone is now a review flag, not a verdict.

---

## 4. Datasets, splits and leakage

**Q. What dataset did you train on?**
- 44,000 PNG images, 512 x 512 RGB, from the ALASKA cover family, with payloads in five families and three
  encodings.
- ALASKA JPEGs (grayscale, QF75) for DCTR.
- ALASKA2 (colour, QF75/90/95, 75,000 per folder) for the JPEG CNN.
- NINJA (897 real-world JPEG covers from phones, screenshots, websites, WhatsApp), COCO val2017 and DIV2K as
  independent clean sets.

**Q. How are the splits made?**
Grouped by cover ID so every stego version of a cover lands in the same split. Leakage is measured by intersecting
cover-ID sets between splits, not assumed.

**Q. Did you find any leakage?**
Yes. A hygiene audit (`tools/audit_split_hygiene.py`) found 2 pixel-identical covers across splits and 23 confirmed
near-duplicate cover pairs (20 test covers leaked into train or validation). We report numbers both with and
without the leaked covers; the headline is the de-leaked number.

**Q. Why not just delete the leaked covers?**
Because the labels and manifests were trained with them; changing the splits mid-project would invalidate every
earlier measurement. Instead, every evaluation tool now takes an exclusion list.

**Q. Are your clean and stego images visually distinguishable by other means?**
Yes, and we flagged it as a confounder. Clean files are RGBA with metadata, stego files are plain RGB. A model
could latch onto that difference. We say this openly in `docs/reproducibility.md`.

---

## 5. Results and numbers (be ready to defend)

**Q. What is the headline result?**
On the project's de-leaked PNG test set, the deployed system raised **0 false alarms on 1,980 clean images** and
missed **1 of 5,940 stego images**.

**Q. And the payload-recovery numbers?**
On the held-out test, **99.92%** of payloads were recovered and the family was correct for **99.90%**. Clean
images produced **0 of 2,000** false payloads. After disarm, **100 of 100** sampled stego images re-analysed as
clean.

**Q. What is the honest check on outside images?**
On 897 NINJA covers the system that first shipped produced false alarms on **12.2%**. The current policy
(`abstain-v4`) produces **1 of 897**, with **15.1%** moving to UNCERTAIN.

**Q. How well does the current SRNet actually do?**
On the sampled test it has AUC **0.740**: strong on `js` / `html_js` (0.99 / 1.0), near chance on `ethereum` /
`url_ip` (0.49). The robust SRNet has AUC **0.9999** on the same sample, but it is still report-only until the
policy is re-fitted.

**Q. What is the JPEG result?**
DCTR at QF75: test AUC **0.923**. JPEG CNN v1: AUC 0.843 / 0.803 / 0.701 at QF 75/90/95; the gate failed narrowly,
so it may clear or abstain but never flag. v2 is in training.

---

## 6. Interface, API and deployment

**Q. Why FastAPI, not Flask?**
Type-safe requests and responses, automatic Swagger at `/docs`, async-ready. Flask has none of these for free.

**Q. Why no React or Vue?**
The dashboard is one page. Vanilla HTML/CSS/JS loads in one request, has no build step, and installs as a PWA.
Adding a framework would mean a bundler, a toolchain and more surface for a reviewer to install.

**Q. How is the model loaded safely?**
`app/checkpoints.py` uses a **restricted unpickler** so a hostile `.pt` cannot execute arbitrary code. Only the
tensor classes and the project's own modules are allowed.

**Q. How does `/health` differ from `/ready`?**
`/health` is liveness: 200 whenever the process is up and lists which models are loaded. `/ready` is readiness:
200 only when the required model (`spatial_srnet.pt`) is loaded. Load balancers can use `/ready` to decide whether
to send traffic.

**Q. How is a request made safe?**
20 MB cap on uploads (streamed, catches chunked bodies). Type and magic-byte check. CORS off by default. Security
headers on every response. The model lock means only one analysis runs at a time (no race on PyTorch state).

**Q. Can I deploy this with Docker?**
Yes: `docker compose up --build`. The image is CPU-only, model weights are **mounted** at `/app/models`, not baked
in. Readiness returns 503 until a checkpoint is present.

---

## 7. Explainability

**Q. How does your Grad-CAM work?**
It takes the gradient of the "stego" class with respect to the final convolutional layer of SRNet, weights the
feature maps by those gradients, and shows the result as a heatmap over the tile that produced the score. The user
can drag the explain tile anywhere on the image to re-score and re-explain.

**Q. What is the suspicious-region map?**
Scores every tile of the whole image and shows them as an overlay with per-tile scores. It is
**experimental** and never changes the verdict.

**Q. What is StegoLocator?**
A U-Net that predicts a mask of pixels suspected to carry the payload. It is report-only.

---

## 8. Threat analysis and disarm

**Q. How do you turn "hidden data" into "it is a PowerShell loader"?**
The extractor returns bytes; `app/threat/analyze.py` tries to decode them (base64, hex, UTF-16, ZIP with
zip-bomb guards), classifies the content (PowerShell, JavaScript, Ethereum address, URL/IP) and maps to MITRE
ATT&CK IDs (T1105, T1059, T1027, ...). URLs/IPs are **defanged** before display.

**Q. Is the recovered payload shown or saved?**
**No.** Only its hash, type and summary leave memory. Payload text is never shown, logged or saved. This rule was
added after Windows Defender flagged files that contained recovered payloads during development.

**Q. How does disarm work?**
It sets the LSB plane of the image to **0** and re-checks the result: no framed payload must survive and no
readable text must be recoverable. We also tested a `random` mode once; it made every image look like stego to our
own detectors, so we dropped it.

**Q. Does disarm damage the image?**
The PSNR after disarm is typically **~53 dB** (imperceptible to a human). The result is a plain RGB PNG without
metadata.

---

## 9. Reproducibility, testing and CI

**Q. How reproducible is this?**
`requirements-lock.txt` pins every package. `Dockerfile` builds a self-contained image. Checkpoint SHA-256s and
dataset provenance are in `docs/reproducibility.md`. The last full suite run is **909 passed, 1 skipped**.

**Q. How do you test the dashboard?**
Unit tests on the pure-JS view helpers (`tests/test_dashboard_view.py` runs them under Node), plus HTML/CSS
contract tests that fail if an element ID moves or an asset version slips.

**Q. What about CI?**
`.github/workflows/ci.yml` runs tests, pip-audit and a Docker build on every push. There is no remote yet, so the
workflow has not run; this is called out in the project report.

**Q. What is `pip-audit`?**
A tool from PyPA that scans pinned requirements for known CVEs. Clean at the last run.

---

## 10. Weaknesses and limits (own them)

**Q. What are the weakest spots in the system?**
- The first SRNet misses short payloads (`ethereum`, `url_ip`, `powershell` as pixel bits).
- Nearest-neighbour upscaling raises false alarms; we abstain on detected upscaling, but bicubic is not caught.
- JPEG support is narrow: DCTR at QF75 only, CNN v1 gate failed, v2 pending.
- Tuning sets (NINJA, COCO/DIV2K) have now been seen by the policy, so a further change needs fresh data.
- A CLEAN result is **not** a safety guarantee: other embedding methods, encrypted or scattered payloads and
  recompressed images are not reliably detected.

**Q. What would you do if you had another month?**
1. Finish the JPEG CNN v2 run and let it flag if the gate passes.
2. Promote the robust SRNet through a fresh policy fit and a frozen test.
3. Collect new independent clean images to re-measure false alarms.
4. Add 4:2:0 JPEG support (the most common real-world format).
5. Run the Docker build and the CI, which still have no recorded result.

---

## 11. Automation (REST and email scanner)

**Q. Can this be automated?**
Yes. `tools/email_scanner.py` reads a mailbox over IMAP, sends every image attachment to `POST /analyze`, and
alerts on STEGO DETECTED, UNCERTAIN or "could not be checked" through console, a Windows notification, and
optionally ntfy push. Only images are sent; text, links and other files are ignored. There is also an n8n
workflow for people who prefer a no-code tool.

**Q. How do you handle credentials?**
The scanner reads host, user and password from environment variables, so no password is ever written to a file or
to the command line. Use a dedicated mailbox.

---

## 12. Model-training facts (bring one line of each to memory)

| Model | Framework | Platform | Loss | Optimiser | Scheduler | Checkpoint |
|---|---|---|---|---|---|---|
| SRNet run2 | PyTorch 2.14 | Colab TPU | Cross-entropy, class-weighted | Adam, lr=1e-4 | Early stop on val AUC | `spatial_srnet.pt` sha e10dbbaa... |
| SRNet robust | PyTorch 2.14 | Colab CUDA | Cross-entropy on synthetic variants | AdamW 1e-4 | 20 epochs x 200 steps | `spatial_srnet_robust.pt` |
| StegoLocator | PyTorch 2.14 | Colab CUDA | BCE + Dice | AdamW 1e-4 | 20 epochs | `stego_locator.pt` |
| DCTR SVM | scikit-learn 1.9 | Local CPU | Hinge (LinearSVC) | - | C chosen on val (0.1) | `jpeg_dctr.npz` |
| JPEG CNN v1 | PyTorch + torchvision | Colab GPU | Cross-entropy | AdamW | One-cycle LR, early stop | `jpeg_cnn.pt` |
| JPEG CNN v2 | PyTorch + torchvision | Kaggle T4 x2 | Cross-entropy | AdamW | Longer schedule from v1 | pending |

---

## 13. The one-minute pitch

> StegoShield is a steganography and stegomalware detection system. It checks an uploaded image through four
> branches — three classical statistical tests, a 12-layer residual network called SRNet, a JPEG detector, and a
> payload-structure extractor — and fuses their scores. A measured decision policy turns the score into one of
> three honest answers: no steganography, potential hidden data, or inconclusive. When a payload is recovered the
> system identifies what it is, maps it to MITRE ATT&CK techniques, and offers a cleaned copy of the image. On
> the project's de-leaked test set we see 0 false alarms in 1,980 clean images and 1 miss in 5,940 stego images.
> The web dashboard, the REST API and an email scanner give three ways to feed images in.
