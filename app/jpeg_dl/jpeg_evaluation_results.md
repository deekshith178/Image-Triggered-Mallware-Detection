# Superseded — do not cite

This file held a JPEG-branch evaluation table that should not be used, for a reason more
fundamental than the numbers being from a smoke test:

**There are no JPEG images in this dataset.** It is 100% PNG — spatial-domain LSB payloads.
JPEGNet detects quantised-DCT-coefficient embedding (JSteg, F5, JMiPOD). Any table claiming
JPEG steganalysis performance here was measuring something else entirely, and the previous
one additionally listed `wow` / `stego_unknown` as algorithms, which this dataset does not
contain.

This is now **enforced in code** rather than left to discipline. `_jpeg_fraction()` guards in
`app/jpeg_dl/train.py` and `app/jpeg_dl/eval.py` refuse a manifest that is under 50% JPEG:

- `train.py` returns `{'skipped': True, 'reason': 'manifest is not JPEG-domain'}` and prints
  why, instead of producing a checkpoint whose metrics would not describe JPEG steganalysis.
- `eval.py` returns the same, and `reports/generate_final_report.py` renders it as a stated
  limitation in the report rather than inventing figures.
- `--allow_non_jpeg` overrides the guard, but prints a warning that the resulting checkpoint
  is not a JPEG steganalysis model.

The API's `applicable: false` response for spatial-domain input is correct behaviour, not a
gap. Evaluating this branch properly requires generating a JPEG-domain variant set — a
separate dataset task, deliberately out of scope.

```bash
python -m app.jpeg_dl.eval    # will skip, and say why
```

See `PROGRESS.md` § "Phase 4" for the full scope note.
