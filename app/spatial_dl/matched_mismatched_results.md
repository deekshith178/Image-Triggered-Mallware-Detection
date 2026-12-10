# Superseded — do not cite

This file held a matched/mismatched evaluation table that should not be used:

- It named `models/spatial_srnet_wow.pt`, a checkpoint that does not exist in this repo.
- It reported 50 total test samples — a smoke test, not the 8,000-image test split.
- It listed `wow`, `lsb` and `stego_unknown` as stego algorithms. This dataset contains none
  of those: the real payload families are `js`, `html_js`, `powershell`, `ethereum`, `url_ip`.
  `stego_unknown` was the symptom of a filename-parsing bug that mislabelled every stego
  image.
- Every ROC-AUC read `0.5000` because each row isolated a single class, leaving AUC
  undefined; the value was hardcoded rather than measured.
- The clean-baseline row showed 0.00% accuracy with 100.00% FPR — i.e. the model flagged
  every clean cover — presented alongside 100% detection rates as though both were wins.

Matched and mismatched evaluations are now written by `app/spatial_dl/eval.py` to
`reports/spatial_eval_<manifest-stem>.md` (plus a `.json` sibling), with each payload family
scored against the shared clean baseline so accuracy, FPR and ROC-AUC are all well defined.

To regenerate:

```bash
python -m app.spatial_dl.eval                                                        # matched
python -m app.spatial_dl.eval --test_manifest data/processed/manifest_test_b64.csv   # mismatched
python -m app.spatial_dl.eval --test_manifest data/processed/manifest_test_zip.csv   # mismatched
```

These require a trained checkpoint at `models/spatial_srnet.pt`; without one they raise
rather than scoring a randomly-initialised network. Train with
`python -m app.spatial_dl.train`.

See `PROGRESS.md` § "Audit Findings" for the full list of corrections.
