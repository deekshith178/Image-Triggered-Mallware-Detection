"""
Fit and evaluate the UNCERTAIN-only secondary trigger (app/ensemble/decision_policy.py).

The trigger turns a CLEAN verdict into UNCERTAIN when the second spatial model (robust
SRNet) scores >= t. It never produces STEGO_DETECTED, so it cannot add false STEGO
verdicts; its cost is clean images withheld as UNCERTAIN.

Fit (VALIDATION only): t = the smallest value with
    (1 + #{val clean images with robust score >= t}) / (n_clean + 1) <= gamma
i.e. at most a fraction gamma of clean images is withheld (conformal n+1 correction),
counted over all val clean images regardless of their other verdicts.

Evaluate (frozen t): test split, the synthetic evasion set and upscaled clean copies,
each with the shipped policy with and without the trigger, through decision_policy.decide
(the code path of POST /analyze). Upscaled copies include the resampling check.

    .venv/Scripts/python tools/fit_secondary_trigger.py --gamma 0.01 \
        --out reports/secondary_trigger [--write_policy models/decision_policy.json]
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ensemble import decision_policy as dp  # noqa: E402
from app.ensemble.fusion import FUSION_WEIGHTS, fuse_scores  # noqa: E402
from app.ensemble.resampling import resampling_evidence  # noqa: E402

CUR = ROOT / "reports/near_uniform_tiles/components"
ROB = ROOT / "reports/promotion_robust/components"
PROMO = ROOT / "reports/promotion_robust"


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["rel_path"]: r for r in csv.DictReader(f)}


def _f(v):
    if v in (None, ""):
        return None
    x = float(v)
    return x if math.isfinite(x) else None


def build(classical, spatial, robust, with_resampling=False):
    rows = []
    for rel, cl in classical.items():
        sp, rb = spatial.get(rel), robust.get(rel)
        if sp is None or rb is None:
            continue
        rs = None
        if with_resampling:
            rs = resampling_evidence(np.array(Image.open(ROOT / rel).convert("RGB"), dtype=np.uint8))
        rows.append({"rel": rel, "label": int(cl["label"]), "family": cl.get("algorithm"), "variant": cl.get("variant"),
                     "vote": _f(cl["classical_vote"]), "evidence": _f(cl["payload_evidence"]),
                     "payload_error": cl.get("payload_error") or None,
                     "h": int(cl.get("height") or 512), "w": int(cl.get("width") or 512),
                     "spatial": _f(sp["spatial_score"]), "spatial_na": sp.get("spatial_not_applicable") or None,
                     "robust": _f(rb["spatial_score"]), "resampling": rs})
    return rows


def decide(policy, r, robust_sha):
    conf = fuse_scores({"classical": r["vote"], "spatial_dl": r["spatial"], "jpeg_dl": None},
                       FUSION_WEIGHTS)["confidence"]
    d = dp.decide(policy, confidence=conf,
                  branch_scores={"classical": r["vote"], "spatial_dl": r["spatial"], "jpeg_dl": None},
                  payload={"applicable": True, "evidence": r["evidence"], "error": r["payload_error"]},
                  image_size={"height": r["h"], "width": r["w"]}, resampling=r["resampling"],
                  spatial_not_applicable=r["spatial_na"],
                  spatial_model_sha256=policy.spatial_model_sha256,
                  secondary=None if r["robust"] is None else {"score": r["robust"], "model_sha256": robust_sha})
    return d["verdict"]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 3), round(100 * (c + h), 3)]


def evaluate(rows, base, trig, robust_sha):
    out = {"n": len(rows), "by_label": {}, "changes": Counter()}
    for label in (0, 1):
        rs = [r for r in rows if r["label"] == label]
        if not rs:
            continue
        b = Counter(decide(base, r, robust_sha) for r in rs)
        t = Counter(decide(trig, r, robust_sha) for r in rs)
        out["by_label"]["clean" if label == 0 else "stego"] = {"n": len(rs), "without_trigger": dict(b),
                                                               "with_trigger": dict(t)}
    for r in rows:
        a, b = decide(base, r, robust_sha), decide(trig, r, robust_sha)
        if a != b:
            out["changes"][f"{'clean' if r['label'] == 0 else r['family']}: {a} -> {b}"] += 1
    out["changes"] = dict(out["changes"])
    clean = out["by_label"].get("clean")
    if clean:
        k = clean["with_trigger"].get("UNCERTAIN", 0) - clean["without_trigger"].get("UNCERTAIN", 0)
        out["clean_withheld_by_trigger"] = {"count": k, "pct": round(100 * k / clean["n"], 3),
                                            "ci95": wilson(k, clean["n"])}
    stego = out["by_label"].get("stego")
    if stego:
        out["stego_clean_before"] = stego["without_trigger"].get("CLEAN", 0)
        out["stego_clean_after"] = stego["with_trigger"].get("CLEAN", 0)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gamma", type=float, default=0.01)
    ap.add_argument("--policy", default="models/decision_policy.json")
    ap.add_argument("--robust_model", default="models/spatial_srnet_robust.pt")
    ap.add_argument("--out", default="reports/secondary_trigger")
    ap.add_argument("--write_policy", default=None)
    args = ap.parse_args(argv)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    base, problem = dp.load_policy(str(ROOT / args.policy))
    if problem:
        raise SystemExit(problem)
    base = dp.with_overrides(base, secondary_trigger_threshold=None, secondary_model_sha256=None,
                             secondary_validation={})
    robust_sha = dp.file_sha256(str(ROOT / args.robust_model))
    meta = json.loads((ROB / "components_val_spatial.meta.json").read_text("utf-8"))
    assert meta.get("spatial_model_sha256") == robust_sha, "robust components were scored with another checkpoint"

    val = build(_read(CUR / "components_val_classical.csv"), _read(CUR / "components_val_spatial.csv"),
                _read(ROB / "components_val_spatial.csv"))
    clean_scores = np.array([r["robust"] for r in val if r["label"] == 0 and r["robust"] is not None])
    n = clean_scores.size
    allowed = int(math.floor(args.gamma * (n + 1))) - 1
    desc = np.sort(clean_scores)[::-1]
    t = float(np.nextafter(desc[allowed], 1.0)) if 0 <= allowed < n else float(np.nextafter(desc[0], 1.0))
    t = min(max(math.ceil(t * 1e6) / 1e6, 1e-6), 1.0)   # round UP so no extra val clean image exceeds t
    validation = {"split": "val", "n_clean": int(n), "gamma": args.gamma, "allowed_clean_exceedances": allowed,
                  "val_clean_withheld": int((clean_scores >= t).sum()),
                  "rule": "smallest t with (1 + #val clean robust >= t)/(n_clean + 1) <= gamma",
                  "robust_checkpoint": Path(args.robust_model).name,
                  "aggregation": "max over non-uniform tiles"}
    trig = dp.with_overrides(base, secondary_trigger_threshold=t, secondary_model_sha256=robust_sha,
                             secondary_validation=validation,
                             name=base.name + f" + secondary trigger (robust SRNet >= {t}, val gamma {args.gamma})")

    results = {"threshold": t, "validation": validation,
               "val": evaluate(val, base, trig, robust_sha)}
    test = build(_read(CUR / "components_test_classical.csv"), _read(CUR / "components_test_spatial.csv"),
                 _read(ROB / "components_test_spatial.csv"))
    results["test"] = evaluate(test, base, trig, robust_sha)
    syn = PROMO / "synthetic_test"
    results["synthetic_evasion"] = evaluate(build(_read(syn / "components_classical.csv"),
                                                  _read(syn / "components_spatial_run2.csv"),
                                                  _read(syn / "components_spatial_robust.csv")), base, trig, robust_sha)
    up = PROMO / "upscaled_val"
    up_rows = build(_read(up / "components_classical.csv"), _read(up / "components_spatial_run2.csv"),
                    _read(up / "components_spatial_robust.csv"), with_resampling=True)
    results["upscaled_val_copies"] = {}
    for variant in sorted({r["variant"] for r in up_rows}):
        results["upscaled_val_copies"][variant] = evaluate([r for r in up_rows if r["variant"] == variant],
                                                           base, trig, robust_sha)

    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    dp.save_policy(trig, str(out / "policy_with_trigger.json"))
    if args.write_policy:
        dp.save_policy(trig, str(ROOT / args.write_policy))
        print("wrote", args.write_policy)
    print(json.dumps({k: v for k, v in results.items() if k != "upscaled_val_copies"}, indent=1))
    for v, r in results["upscaled_val_copies"].items():
        print(v, r["by_label"].get("clean"), r.get("clean_withheld_by_trigger"))


if __name__ == "__main__":
    main()
