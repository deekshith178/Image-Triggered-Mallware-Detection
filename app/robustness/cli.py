"""
CLI for robustness evaluation.

    python evaluate_robustness.py --n_covers 200 --workers 6 \
        --output_dir reports/robustness/classical_200

Defaults: held-out manifest_test.csv; train/val manifests checked for cover leakage;
classical detectors + JPEG-only dct_histogram; thresholds frozen on validation data from
reports/evaluation_full/. Add `--detectors ... srnet` to include the SRNet checkpoint
(its sha256 is recorded; ~0.45 s/image/transform on CPU).
"""

import argparse
import sys

from app.robustness.pipeline import (DEFAULT_HOLDOUT_CHECK, DEFAULT_THRESHOLD_FILES,
                                     RobustnessPipeline)
from app.robustness.transforms import TRANSFORMS


def main(argv=None):
    p = argparse.ArgumentParser(description="StegoShield robustness evaluation on held-out copies")
    p.add_argument("--manifest", default="data/processed/manifest_test.csv")
    p.add_argument("--output_dir", default="reports/robustness/run")
    p.add_argument("--n_covers", type=int, default=200,
                   help="cover groups to sample (each = 1 clean + its stego files); 0 = all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--detectors", nargs="+",
                   default=["chi_square", "rs_analysis", "sample_pair", "dct_histogram"],
                   choices=["chi_square", "rs_analysis", "sample_pair", "srnet", "dct_histogram"])
    p.add_argument("--transforms", nargs="+", default=["all"],
                   help=f"subset of: {', '.join(TRANSFORMS)}")
    p.add_argument("--threshold_files", nargs="*", default=DEFAULT_THRESHOLD_FILES)
    p.add_argument("--holdout_check_manifests", nargs="*", default=DEFAULT_HOLDOUT_CHECK)
    p.add_argument("--srnet_model_path", default="models/spatial_srnet.pt")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--n_bootstrap", type=int, default=500)
    p.add_argument("--keep_transformed", action="store_true",
                   help="keep transformed files (default: delete after scoring, keep sha256)")
    p.add_argument("--list_transforms", action="store_true")
    p.add_argument("--report_only", action="store_true",
                   help="recompute metrics/report from an existing --output_dir (no re-scoring)")
    a = p.parse_args(argv)

    if a.list_transforms:
        for t in TRANSFORMS.values():
            print(f"{t.name:24s} {t.domain:8s} {t.family:20s} {t.params}")
        return 0

    if a.report_only:
        res = RobustnessPipeline.rebuild_report(a.output_dir, n_bootstrap=a.n_bootstrap)
        print(f"Rebuilt reports in {a.output_dir} ({len(res['metrics'])} metric rows)")
        return 0

    pipe = RobustnessPipeline(
        manifest=a.manifest, output_dir=a.output_dir,
        n_covers=a.n_covers or None, seed=a.seed, detectors=a.detectors,
        transforms=a.transforms, threshold_files=a.threshold_files,
        holdout_check_manifests=a.holdout_check_manifests,
        srnet_model_path=a.srnet_model_path, workers=a.workers,
        keep_transformed=a.keep_transformed, n_bootstrap=a.n_bootstrap)
    res = pipe.run()
    print(f"Wrote {a.output_dir}/robustness_report.md, robustness_dashboard.html, "
          f"robustness_results.json, per_image.csv ({res['runtime_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
