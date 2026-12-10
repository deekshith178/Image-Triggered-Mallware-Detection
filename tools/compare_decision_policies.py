"""
Compare two complete decision setups on the same images: each setup is a spatial-component
CSV (SRNet scores from tools/extract_decision_components.py) plus a decision-policy JSON.
The classical vote and payload evidence are shared. Every verdict goes through
fuse_scores + decision_policy.decide, the code path of POST /analyze.

    .venv/Scripts/python tools/compare_decision_policies.py --split test \
        --classical reports/near_uniform_tiles/components/components_test_classical.csv \
        --a_name current --a_spatial reports/near_uniform_tiles/components/components_test_spatial.csv \
        --a_policy models/decision_policy.json \
        --b_name candidate --b_spatial reports/promotion_robust/components/components_test_spatial.csv \
        --b_policy reports/promotion_robust/candidate_policy.json \
        --out reports/promotion_robust/test_comparison.json

Reports per setup: coverage, decisive accuracy, clean FPR and stego FNR (abstentions
counted separately), per family, Wilson 95% intervals; and how many verdicts differ.
The top-level numbers cover every image; `subsets` repeats them for the split-hygiene
subsets of data/split_exclusions.json (de-leaked, de-leaked bit-0 scope, two-plane stego;
see app/evaluation/exclusions.py). `--no_exclusions` skips them.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ensemble import decision_policy as dp  # noqa: E402
from app.evaluation import exclusions as ex  # noqa: E402
from app.ensemble.fusion import FUSION_WEIGHTS, fuse_scores  # noqa: E402


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return {r["rel_path"]: r for r in csv.DictReader(f)}


def _f(v):
    if v in (None, ""):
        return None
    x = float(v)
    return x if math.isfinite(x) else None


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 3), round(100 * (c + h), 3)]


def verdicts(spatial, classical, policy):
    out = {}
    for rel, cl in classical.items():
        sp = spatial.get(rel)
        if sp is None:
            continue
        s, vote = _f(sp["spatial_score"]), _f(cl["classical_vote"])
        conf = fuse_scores({"classical": vote, "spatial_dl": s, "jpeg_dl": None}, FUSION_WEIGHTS)["confidence"]
        h, w = int(cl.get("height") or 512), int(cl.get("width") or 512)
        d = dp.decide(policy, confidence=conf,
                      branch_scores={"classical": vote, "spatial_dl": s, "jpeg_dl": None},
                      payload={"applicable": True, "evidence": _f(cl["payload_evidence"]),
                               "error": cl.get("payload_error") or None},
                      image_size={"height": h, "width": w},
                      spatial_not_applicable=sp.get("spatial_not_applicable") or None,
                      spatial_model_sha256=policy.spatial_model_sha256)
        out[rel] = (int(cl["label"]), cl.get("family") or cl.get("algorithm"), d["verdict"], d["rule"])
    return out


def summarise(v):
    rows = list(v.values())
    res = {"n": len(rows), "rules": dict(Counter(r[3] for r in rows))}
    for name, sel in (("all", lambda r: True), ("clean", lambda r: r[0] == 0), ("stego", lambda r: r[0] == 1)):
        rs = [r for r in rows if sel(r)]
        dec = [r for r in rs if r[2] != "UNCERTAIN"]
        correct = sum((r[2] == "STEGO_DETECTED") == (r[0] == 1) for r in dec)
        res[name] = {"n": len(rs), "abstained": len(rs) - len(dec),
                     "coverage_pct": round(100 * len(dec) / max(1, len(rs)), 3),
                     "decisive_errors": len(dec) - correct,
                     "selective_error_pct": round(100 * (len(dec) - correct) / max(1, len(dec)), 3),
                     "selective_error_ci95": wilson(len(dec) - correct, len(dec))}
    clean = [r for r in rows if r[0] == 0]
    fp = sum(r[2] == "STEGO_DETECTED" for r in clean)
    res["clean_fpr_pct"] = round(100 * fp / max(1, len(clean)), 3)
    res["clean_fpr_ci95"] = wilson(fp, len(clean))
    fam = {}
    for f in sorted({r[1] for r in rows if r[0] == 1}):
        rs = [r for r in rows if r[1] == f]
        det = sum(r[2] == "STEGO_DETECTED" for r in rs)
        fam[f] = {"n": len(rs), "detected_pct": round(100 * det / len(rs), 3),
                  "missed_as_clean": sum(r[2] == "CLEAN" for r in rs),
                  "uncertain": sum(r[2] == "UNCERTAIN" for r in rs)}
    res["per_family"] = fam
    return res


def summarise_subsets(v, exclusions):
    """summarise() for each split-hygiene subset; the two-plane subset has stego rows only."""
    keys = list(v)
    masks = exclusions.masks(keys, [v[k][0] for k in keys])
    return {name: summarise({k: v[k] for k, m in zip(keys, masks[name]) if m})
            for name in ex.SUBSETS if name != ex.ALL}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for a in ("split", "classical", "a_name", "a_spatial", "a_policy", "b_name", "b_spatial", "b_policy", "out"):
        ap.add_argument(f"--{a}", required=True)
    ap.add_argument("--no_payload_rule", action="store_true",
                    help="evaluate both policies with the payload-structure rule disabled")
    ap.add_argument("--exclusions", default=None, help="exclusion list (default data/split_exclusions.json)")
    ap.add_argument("--no_exclusions", action="store_true", help="report all images only")
    args = ap.parse_args(argv)
    exclusions = None if args.no_exclusions else ex.load_exclusions(args.exclusions)
    classical = _read(args.classical)
    setups = {}
    for tag in ("a", "b"):
        policy, problem = dp.load_policy(getattr(args, f"{tag}_policy"))
        if problem:
            print(f"{tag}: policy problem: {problem}")
        if args.no_payload_rule:
            policy = dp.without_payload_rule(policy)
        setups[getattr(args, f"{tag}_name")] = verdicts(_read(getattr(args, f"{tag}_spatial")), classical, policy)
    (na, va), (nb, vb) = setups.items()
    common = set(va) & set(vb)
    changes = Counter((va[k][0], va[k][2], vb[k][2]) for k in common if va[k][2] != vb[k][2])
    result = {"split": args.split, "images": len(common), "payload_rule": not args.no_payload_rule,
              na: summarise({k: va[k] for k in common}), nb: summarise({k: vb[k] for k in common}),
              "verdict_changes": {f"label{l}: {a} -> {b}": n for (l, a, b), n in sorted(changes.items())}}
    if exclusions is not None:
        result["exclusions"] = exclusions.describe()
        for name, v in ((na, va), (nb, vb)):
            result[name]["subsets"] = summarise_subsets({k: v[k] for k in common}, exclusions)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name in (na, nb):
        s = result[name]
        print(f"{name}: clean FPR {s['clean_fpr_pct']}% {s['clean_fpr_ci95']} | coverage {s['all']['coverage_pct']}% "
              f"| selective error {s['all']['selective_error_pct']}% | rules {s['rules']}")
        print("   ", {f: (v['detected_pct'], v['missed_as_clean'], v['uncertain']) for f, v in s["per_family"].items()})
        for sub, t in s.get("subsets", {}).items():
            print(f"    [{sub}] n {t['n']} | clean FPR {t['clean_fpr_pct']}% {t['clean_fpr_ci95']} | "
                  f"stego {t['stego']['n']} missed-as-clean "
                  f"{sum(f['missed_as_clean'] for f in t['per_family'].values())} | coverage {t['all']['coverage_pct']}%")
    print("verdict changes:", result["verdict_changes"])


if __name__ == "__main__":
    main()
