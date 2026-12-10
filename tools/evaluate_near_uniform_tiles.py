"""
Effect of skipping near-uniform tiles (app/spatial_dl/predict.py) on upscaled copies.

For each copy, the "before" decision uses the plain max-over-tiles SRNet score with the
policy file that was shipped before the change, and the "after" decision uses the
max over non-uniform tiles with the re-fitted policy. Both use the same classical vote and
payload evidence, the same code path as POST /analyze (fuse_scores + decide), and are
reported with and without the upscaling check (app/ensemble/resampling.py), because that
check already withholds nearest/bilinear x2 copies.

Inputs are component CSVs written by tools/extract_decision_components.py:
  --before_spatial  spatial part scored with the plain max (or the older extraction)
  --after_spatial   spatial part scored with the near-uniform rule
  --classical       classical,payload parts of the same copies
Usage:
  .venv/Scripts/python tools/evaluate_near_uniform_tiles.py --manifest <copies>/manifest_upscaled.csv \
      --before_spatial ... --after_spatial ... --classical ... \
      --before_policy reports/near_uniform_tiles/decision_policy_before.json \
      --after_policy models/decision_policy.json --out reports/near_uniform_tiles/upscaled_test.json
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ensemble import decision_policy as dp  # noqa: E402
from app.ensemble.fusion import FUSION_WEIGHTS, fuse_scores  # noqa: E402
from app.ensemble.resampling import resampling_evidence  # noqa: E402


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["rel_path"]: r for r in csv.DictReader(f)}


def _f(v):
    return None if v in (None, "") else float(v)


def _decide(policy, sp, cl, h, w, resampling):
    s = _f(sp["spatial_score"])
    vote = _f(cl["classical_vote"])
    conf = fuse_scores({"classical": vote, "spatial_dl": s, "jpeg_dl": None}, FUSION_WEIGHTS)["confidence"]
    d = dp.decide(policy, confidence=conf,
                  branch_scores={"classical": vote, "spatial_dl": s, "jpeg_dl": None},
                  payload={"applicable": True, "evidence": _f(cl["payload_evidence"]),
                           "error": cl["payload_error"] or None},
                  image_size={"height": h, "width": w}, resampling=resampling,
                  spatial_not_applicable=sp.get("spatial_not_applicable") or None,
                  spatial_model_sha256=policy.spatial_model_sha256)
    return s, conf, d["verdict"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for a in ("manifest", "before_spatial", "after_spatial", "classical", "before_policy",
              "after_policy", "out"):
        ap.add_argument(f"--{a}", required=True)
    args = ap.parse_args(argv)

    with open(args.manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    before, after, cl = _read(args.before_spatial), _read(args.after_spatial), _read(args.classical)
    pol = {"before": dp.load_policy(args.before_policy), "after": dp.load_policy(args.after_policy)}
    for k, (p, problem) in pol.items():
        if problem:
            raise SystemExit(f"{k} policy: {problem}")
    pol = {k: v[0] for k, v in pol.items()}

    per = defaultdict(lambda: defaultdict(int))
    detail = []
    for r in rows:
        key = r["rel_path"]
        rgb = np.array(Image.open(key).convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        res = resampling_evidence(rgb)
        v = per[r["variant"]]
        v["n"] += 1
        out = {"rel_path": key, "variant": r["variant"], "resampling_score": res.get("score")}
        for name, sp in (("before", before[key]), ("after", after[key])):
            # resampling=None: the upscaling check is not applied.
            s, conf, no_check = _decide(pol[name], sp, cl[key], h, w, None)
            _, _, with_check = _decide(pol[name], sp, cl[key], h, w, res)
            v[f"{name}_srnet_ge_0.81"] += int(s is not None and s >= 0.81)
            v[f"{name}_stego_no_check"] += int(no_check == "STEGO_DETECTED")
            v[f"{name}_uncertain_no_check"] += int(no_check == "UNCERTAIN")
            v[f"{name}_stego_with_check"] += int(with_check == "STEGO_DETECTED")
            v[f"{name}_uncertain_with_check"] += int(with_check == "UNCERTAIN")
            out.update({f"{name}_srnet": s, f"{name}_confidence": conf,
                        f"{name}_verdict_no_check": no_check, f"{name}_verdict": with_check})
        detail.append(out)
    result = {"manifest": Path(args.manifest).name, "label": "clean copies (every copy is a false "
              "alarm if STEGO)", "policies": {k: p.name for k, p in pol.items()},
              "thresholds": {k: p.stego_threshold for k, p in pol.items()},
              "per_variant": {k: dict(v) for k, v in sorted(per.items())}}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(Path(args.out).with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(detail[0]))
        wr.writeheader(); wr.writerows(detail)
    print(json.dumps(result["per_variant"], indent=1))


if __name__ == "__main__":
    main()
