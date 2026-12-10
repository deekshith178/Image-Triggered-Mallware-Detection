# False alarms on independent clean images

Every false-alarm rate measured before 2026-10-22 came from this project's own dataset: icon
covers with transparent-black top rows. This page measures the **deployed** system on clean
images from outside that dataset. Nothing was tuned on these images, and none was filtered by
any model's output.

Tool: `tools/evaluate_independent_clean.py`. It works with the NINJA covers or with any folder
of PNG / JPEG files (for example your own screenshots under `data/raw/independent_clean/`).

## Why the covers count as clean, and why no model filtered them

The NINJA covers are clean because of their provenance: they are the unembedded originals
of each cover/stego pair, and every stego file differs from its cover. A detector cannot
certify an image as clean. Keeping only the covers a model calls clean and then measuring
false alarms on them would give about 0% by construction, so all 897 covers were used.

## Setup (fixed before the run)

- Inputs: all 897 NINJA cover JPEGs (299 sources × QF 70/80/90, 5 categories). Each was
  decoded to RGB and analysed as a PNG of the same pixels, exactly what the service sees for
  a photo saved as PNG. That is in scope. A JPEG upload is out of scope and gets UNCERTAIN.
- System: `models/decision_policy.json` ("abstain-v2", threshold 0.4913), run2 SRNet
  (`e10dbbaa…`), the real `EnsembleDetector.analyze` path, CPU, 6 processes.
- A STEGO DETECTED verdict counts as a false alarm.

```bash
.venv/Scripts/python tools/evaluate_independent_clean.py --ninja_covers "jpeg dataset/NINJA" --workers 6 --out reports/independent_clean/ninja_covers_png
```

## Result (2026-10-22)

| | Images |
|---|---|
| **STEGO DETECTED (false alarm)** | **109 / 897 = 12.2%** (Wilson 10.2–14.5%; cluster bootstrap over sources 9.1–15.6%) |
| UNCERTAIN | 27 (all smaller than 256 px, out of scope by design) |
| NO STEGO DETECTED | 761 |

On the project's own test split the same system has 0 false alarms in 2,000 images.

| Category | False alarms | Quality of the original | False alarms |
|---|---|---|---|
| Camera | 10 / 180 (5.6%) | QF70 | 49 / 299 (16.4%) |
| Screenshots | 11 / 189 (5.8%) | QF80 | 26 / 299 (8.7%) |
| Social Media | 24 / 204 (11.8%) | QF90 | 34 / 299 (11.4%) |
| Websites | 38 / 156 (24.4%) | | |
| WhatsApp | 26 / 168 (15.5%) | | |

57 of the 299 source photos produced at least one false alarm; 24 produced one at all three
qualities.

## What causes them (`diagnosis.json`)

The fused confidence is 0.6 × SRNet + 0.4 × classical vote, and STEGO starts at 0.4913.

- **Classical branch: 60 false alarms.** The classical consensus called 62 covers STEGO, and
  all 62 became false alarms: a vote of 1 adds 0.4, so SRNet then needs only 0.15. This
  accounts for 35 of the 38 Websites false alarms.
- **SRNet: 48 false alarms**, with SRNet ≥ 0.82, enough on its own. 45 of them score ≥ 0.9.
- **Payload-structure rule: 1 false alarm** (Camera/000027 at QF90, text evidence 5.52, just
  above the cutoff of 5).

## What it means

The 0% false-alarm figure holds only for this project's dataset. On real photos, screenshots
and web images saved as PNG, about one image in eight is wrongly flagged. Both fused
detectors contribute, so neither can be blamed alone. Any change to the policy, the weights or
the classical rules must be validated on images like these, with a separate split, before it
is accepted. Tuning on this set would invalidate it as an evaluation set.

The display-only DCTR JPEG detector is a separate model with separate numbers: it flags
27.7% of the NINJA test-split covers at its own threshold (`docs/jpeg_dctr.md`). Its train
and validation covers were seen in training, so they are not reported as false alarms.

## Fix shipped: abstain-v3 (2026-10-22)

The score band alone no longer reports STEGO DETECTED; a high score without payload evidence
gives UNCERTAIN (`band_only_evidence`). It was chosen on separate COCO + DIV2K fit and
validation halves, then checked once on these covers: false STEGO **109 -> 1** (the remaining
one is the payload rule, Camera/000027 QF90), UNCERTAIN 27 -> 135 (15%). Details, the other
candidates and the costs are in `docs/decision_policy.md` §10.

## Evidence

`reports/independent_clean/ninja_covers_png/`: `summary.md`, `summary.json`,
`per_image.csv` (hashes, sizes, verdicts and scores only), `diagnosis.json` and `run.log`.
