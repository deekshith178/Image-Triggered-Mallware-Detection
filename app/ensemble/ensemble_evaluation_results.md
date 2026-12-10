# Superseded — do not cite

This file held a 50-image smoke-test table that should not be used:

- **Overall Accuracy `80.00%` was reported alongside TPR `100.00%` and FPR `100.00%`.** A
  detector that flags every image — clean and stego alike — has *zero* discriminative power.
  Its P_E was correspondingly `0.5000`, i.e. chance. The 80% figure was simply the stego
  share of a 40-clean/10-stego sample, and it was presented as a headline result.
- Every ROC-AUC read `0.5000` because each row isolated a single class, leaving AUC
  undefined; the value was hardcoded rather than measured.
- It listed `wow`, `lsb` and `stego_unknown` as algorithms. This dataset contains none of
  those — the real payload families are `js`, `html_js`, `powershell`, `ethereum`, `url_ip`.
- The values `80.00`, `0.8889`, `0.6250` and `0.5000` were subsequently **hardcoded as
  fallback defaults** in `reports/generate_final_report.py`, so a run that produced no
  metrics at all still printed this table as though it had measured something. Those
  fallbacks have been removed: a missing metric now renders as *not measured*.

This is why every harness in the project now reports the **majority-class baseline** next to
its accuracy. Under a 1:3 clean/stego split, a detector that always answers "stego" scores
75%, so accuracy alone cannot distinguish a working detector from a broken one.

To regenerate honestly:

```bash
python -m app.ensemble.eval_ensemble                    # full test split
python -m app.ensemble.eval_ensemble --max_per_class 50 # faster partial run
```

Output lands here, plus `ensemble_evaluation_results.json` and a per-image
`ensemble_evaluation_detail.csv`. Without a trained checkpoint at
`models/spatial_srnet.pt` the run is marked **DEGRADED** in its own output, because the deep
branch is excluded from fusion and the numbers describe the classical branch alone.

See `PROGRESS.md` § "Audit Findings" for the full list of corrections.
