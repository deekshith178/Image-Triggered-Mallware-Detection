"""
Per-family TPR / FPR / ROC-AUC with 95% confidence intervals from evaluate.py outputs.

evaluate.py reports bootstrap CIs only for overall metrics. This reads each run's
predictions.csv (predictions already use the validation-frozen threshold) and, for every
detector and stego family (each family paired with the split's shared clean covers),
reports:
  - TPR with a Wilson score interval over that family's stego images,
  - FPR with a Wilson score interval over the clean images,
  - ROC-AUC with a stratified percentile bootstrap interval (clean and stego resampled
    separately). When the observed AUC is exactly 1.0 the bootstrap interval is [1, 1];
    that reflects the sample, not certainty about the population.
Detector errors (empty predictions) count as clean predictions with score 0, as in the
pipeline's overall metrics; their number is reported.

Usage:
  python tools/per_family_ci.py RUN_DIR [RUN_DIR ...] [--detectors a,b] [--out PREFIX]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score


def wilson(k: int, n: int, level: float = 0.95):
    if n == 0:
        return None, None, None
    z = norm.ppf(0.5 + level / 2)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_auc(neg: np.ndarray, pos: np.ndarray, n_boot: int, seed: int, level: float = 0.95):
    if len(neg) == 0 or len(pos) == 0:
        return None, None, None
    y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
    auc = float(roc_auc_score(y, np.r_[neg, pos]))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        bn = neg[rng.integers(0, len(neg), len(neg))]
        bp = pos[rng.integers(0, len(pos), len(pos))]
        boots[b] = roc_auc_score(y, np.r_[bn, bp])
    alpha = (1 - level) / 2
    return auc, float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))


def summarize_run(run_dir: Path, detectors, n_boot: int, seed: int):
    pred = pd.read_csv(run_dir / "predictions.csv", dtype={"cover_id": str})
    thresholds = {}
    thr_path = run_dir / "frozen_thresholds.json"
    if thr_path.exists():
        thresholds = json.loads(thr_path.read_text(encoding="utf-8"))
        thresholds = thresholds.get("thresholds", thresholds)
    available = [c[: -len("_score")] for c in pred.columns if c.endswith("_score")]
    names = [d for d in (detectors or available) if d in available]

    clean = pred[pred["label"] == 0]
    families = sorted(pred.loc[pred["label"] == 1, "algorithm"].unique())
    rows = []
    for name in names:
        errors = int(pred[f"{name}_score"].isna().sum())
        scores = pred[f"{name}_score"].fillna(0.0).to_numpy(dtype=float)
        preds = pred[f"{name}_pred"].fillna(0).to_numpy(dtype=int)
        neg_mask = (pred["label"] == 0).to_numpy()
        fp = int(preds[neg_mask].sum())
        fpr, fpr_lo, fpr_hi = wilson(fp, int(neg_mask.sum()))
        thr = thresholds.get(name, {})
        for fam in families + ["ALL"]:
            pos_mask = (pred["label"] == 1).to_numpy().copy()
            if fam != "ALL":
                pos_mask &= (pred["algorithm"] == fam).to_numpy()
            tp = int(preds[pos_mask].sum())
            tpr, tpr_lo, tpr_hi = wilson(tp, int(pos_mask.sum()))
            auc, auc_lo, auc_hi = bootstrap_auc(scores[neg_mask], scores[pos_mask], n_boot, seed)
            rows.append({
                "split_dir": run_dir.name, "detector": name, "family": fam,
                "n_stego": int(pos_mask.sum()), "n_clean": int(neg_mask.sum()),
                "threshold": thr.get("selected_threshold"),
                "target_met": thr.get("target_met"),
                "tp": tp, "tpr": tpr, "tpr_ci": [tpr_lo, tpr_hi],
                "fp": fp, "fpr": fpr, "fpr_ci": [fpr_lo, fpr_hi],
                "auc": auc, "auc_ci": [auc_lo, auc_hi],
                "errors": errors,
            })
    return rows


def pct(v, lo_hi):
    if v is None:
        return "n/a"
    return f"{100 * v:.1f} [{100 * lo_hi[0]:.1f}, {100 * lo_hi[1]:.1f}]"


def to_markdown(rows) -> str:
    lines = [
        "| Run | Detector | Family | n stego | Threshold | TPR % [95% CI] | FPR % [95% CI] | ROC-AUC [95% CI] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        thr = "n/a" if r["threshold"] is None else f"{r['threshold']:.3f}"
        if r["target_met"] is False:
            thr += " ⚠ infeasible"
        auc = "n/a" if r["auc"] is None else f"{r['auc']:.4f} [{r['auc_ci'][0]:.4f}, {r['auc_ci'][1]:.4f}]"
        lines.append(
            f"| {r['split_dir']} | `{r['detector']}` | {r['family']} | {r['n_stego']} | {thr} | "
            f"{pct(r['tpr'], r['tpr_ci'])} | {pct(r['fpr'], r['fpr_ci'])} | {auc} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--detectors", default=None, help="comma-separated subset (default: all in the run)")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="write OUT.json and OUT.md")
    args = ap.parse_args(argv)

    detectors = [d.strip() for d in args.detectors.split(",")] if args.detectors else None
    rows = []
    for run in args.run_dirs:
        rows.extend(summarize_run(Path(run), detectors, args.n_boot, args.seed))
    md = to_markdown(rows)
    if args.out:
        Path(args.out + ".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        Path(args.out + ".md").write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
