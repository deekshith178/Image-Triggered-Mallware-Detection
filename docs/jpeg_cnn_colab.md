# Training the JPEG CNN in Google Colab

`StegoShield_Colab_JPEG.ipynb` trains the service's JPEG CNN (`JPEGNet`, the
"JPEG model (CNN)" in the dashboard) and exports `jpeg_dl.pt`, which the service loads from
`models/` without code changes. Regenerate the notebook with
`python tools/build_colab_jpeg_notebook.py`; `tests/test_colab_jpeg_notebook.py` runs it
end to end on CPU with a tiny dataset.

## Steps

1. **Dataset (local).**
   - `tools/download_alaska_covers.py` downloads 18,000 ALASKA v2 512×512 grayscale
     quality-75 covers into `data/raw/alaska_qf75_gray512/covers/`. It is a seeded subset and
     can be resumed. URL lists are in `urls_all_18000.txt` / `urls_missing.txt` for manual
     downloading.
   - `tools/generate_jpeg_stego.py` writes J-UNIWARD, UERD and nsF5 stego at 0.4 bpnzAC
     (conseal 2025.11 + jpeglib 1.0.2, `requirements-dataset.txt`).
   - `tools/package_jpeg_dataset.py` makes `splits.csv` (70/15/15, grouped by cover,
     near-duplicate covers merged, seed 42) and `data/raw/alaska_jpeg_stego.zip`.
2. **Upload** the zip to Google Drive as `MyDrive/StegoShield/alaska_jpeg_stego.zip`.
3. **Colab:** open the notebook, choose Runtime → Change runtime type → **GPU**, then Run all.
   Progress is saved to `MyDrive/StegoShield/jpeg_models/` every epoch. After a disconnect,
   Run all again to resume.
4. **Install:** download `jpeg_dl.pt` and `jpeg_test_results.json`, and copy them into the
   project's `models/` folder.

## What the notebook does

- Same preprocessing as `app/jpeg_dl/predict.py`: `convert('L')`, centre crop 256, /255.
  `app/jpeg_dl/model.py` is embedded verbatim.
- Two variants: **A** is JPEGNet as originally defined. **B** adds the fixed high-pass front
  end (`JPEGNet(highpass=True)`: KV, first/second-order differences and SQUARE 3×3,
  not trained). A network that average-pools raw pixels mostly sees image content, because
  the stego signal is a ±1 coefficient change. The checkpoint records `highpass`, and older
  checkpoints load as A.
- Training uses cover/stego pairs, one stego method per pair drawn at random, so the classes
  are balanced. Cover and stego get the same rotation/flip; the 8×8 grid stays aligned. It
  uses AdamW, cosine schedule, mixed precision on GPU, up to 40 epochs, and early stopping on
  validation AUC (patience 8).
- Choice: the variant with the higher **validation** AUC. The threshold is the minimum
  validation P_E. Both are frozen before the test split is scored, **once**.
- Report: test AUC, P_E, FPR, TPR, precision, majority baseline; per method; and 95%
  intervals from a bootstrap over cover groups.

## What it does not change

The service still answers **UNCERTAIN** for every JPEG: the decision policy keeps JPEG out
of scope (`unsupported_input`). A loaded `jpeg_dl.pt` adds the JPEG branch to the fused
confidence, using the existing hand-set JPEG weights, but changes no verdict. Letting it
decide verdicts would need its own validated policy.

## Expectations

J-UNIWARD and UERD at 0.4 bpnzAC are hard. Strong published detectors use larger networks
and far more data. A modest validated AUC is the realistic outcome, and the number the
notebook reports is the claim. The ALASKA images are CC BY-NC-ND 4.0: keep the zip and the
images private.
