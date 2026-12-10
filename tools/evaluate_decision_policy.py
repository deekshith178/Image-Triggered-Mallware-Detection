"""
Fit the final-verdict decision policy on VALIDATION data and compare it with the existing
(legacy) policy on the same held-out TEST images.

Inputs are the per-image detector outputs written by tools/extract_decision_components.py
(classical vote, SRNet max-over-tiles score, payload-structure evidence). Every decision is
made by app.ensemble.decision_policy.decide with the confidence computed by
app.ensemble.fusion.fuse_scores, i.e. the same code path as POST /analyze.

Steps
  1. Score types and calibration: raw spatial score and fused confidence on val and test
     (Brier, ECE, reliability bins); Platt and isotonic maps fitted on val, scored on test.
  2. Abstention thresholds on the fused confidence, fitted on val only
     (app.evaluation.thresholding.select_abstention_thresholds) for a grid of (alpha, beta)
     and two fit modes: "policy" counts the payload-structure rule (alpha / beta bound the
     false-alarm / miss rates of the whole policy) and "band" ignores it (they bound the
     score band alone). The configuration given by --alpha/--beta/--fit_mode is evaluated
     as "fitted policy" and optionally written; the other mode is reported beside it.
  3. Test comparison on identical images: legacy band (+ payload rule), legacy as scored by
     evaluate.py (UNCERTAIN counted as "not stego"), the fitted policy, each with and without
     the payload rule, and two degraded scenarios (spatial branch missing, payload check
     failed). Coverage, selective error, FPR, FNR with Wilson 95% intervals, per family.

The test split is never used to choose anything: thresholds and the (alpha, beta) choice
come from validation only, and the test results are reported for the pre-set choice.

Usage:
  .venv/Scripts/python tools/evaluate_decision_policy.py --alpha 0.01 --beta 0.05 \
      --out reports/decision_policy [--write_policy models/decision_policy.json]
"""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ensemble import decision_policy as dp  # noqa: E402
from app.ensemble.fusion import FUSION_WEIGHTS, fuse_scores  # noqa: E402
from app.evaluation import exclusions as ex  # noqa: E402
from app.evaluation.calibration import ProbabilityCalibrator, compute_brier_score, compute_ece  # noqa: E402
from app.evaluation.thresholding import select_abstention_thresholds  # noqa: E402

FAMILIES = ("clean", "html_js", "js", "powershell", "ethereum", "url_ip")
GRID_ALPHA = (0.001, 0.002, 0.005, 0.01, 0.05)
GRID_BETA = (0.01, 0.05, 0.10, 0.25, 0.50)


def _float(v):
    if v is None or v == "":
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def load_components(directory: Path, split: str):
    """Merge the spatial and classical/payload CSVs of one split on rel_path."""
    def read(path):
        with open(path, newline="", encoding="utf-8") as f:
            return {r["rel_path"]: r for r in csv.DictReader(f)}
    sp = read(directory / f"components_{split}_spatial.csv")
    cl = read(directory / f"components_{split}_classical.csv")
    missing = set(sp) ^ set(cl)
    if missing:
        raise SystemExit(f"{split}: {len(missing)} images are in only one component file; "
                         "finish the extraction first")
    meta = json.loads((directory / f"components_{split}_spatial.meta.json").read_text("utf-8"))
    meta["manifest"] = str(meta.get("manifest", "")).replace("\\", "/")
    rows = []
    for key in sorted(sp):
        a, b = sp[key], cl[key]
        rows.append({
            "rel_path": key, "label": int(a["label"]), "family": a["algorithm"],
            "variant": a["variant"], "height": int(a["height"]), "width": int(a["width"]),
            "spatial": _float(a["spatial_score"]), "spatial_error": a["spatial_error"],
            "spatial_not_applicable": a.get("spatial_not_applicable") or None,
            "vote": _float(b["classical_vote"]), "classical_error": b["classical_error"],
            "evidence": _float(b["payload_evidence"]), "payload_error": b["payload_error"],
        })
    return rows, meta


def fused_confidence(row, drop_spatial=False):
    scores = {"classical": row["vote"], "spatial_dl": None if drop_spatial else row["spatial"],
              "jpeg_dl": None}
    try:
        return fuse_scores(scores, FUSION_WEIGHTS)["confidence"]
    except Exception:
        return None


def decide_row(policy, row, sha, conf, drop_spatial=False, payload_failed=False):
    payload = ({"applicable": True, "evidence": None, "error": "simulated failure"}
               if payload_failed else
               {"applicable": True, "evidence": row["evidence"],
                "error": row["payload_error"] or None})
    return dp.decide(
        policy, confidence=conf,
        branch_scores={"classical": row["vote"],
                       "spatial_dl": None if drop_spatial else row["spatial"], "jpeg_dl": None},
        branch_reasons={"spatial_dl": "branch removed (degraded scenario)"} if drop_spatial else {},
        payload=payload, is_jpeg=False,
        image_size={"height": row["height"], "width": row["width"]},
        spatial_not_applicable=None if drop_spatial else row.get("spatial_not_applicable"),
        spatial_model_sha256=sha)


def wilson(k, n, level=0.95):
    if n == 0:
        return None
    z = norm.ppf(0.5 + level / 2)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(p, 6), round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def summarize(labels, verdicts, families=None):
    """Coverage and error metrics; abstentions (UNCERTAIN) are neither right nor wrong."""
    y = np.asarray(labels)
    v = np.asarray(verdicts)
    decided = v != dp.UNCERTAIN
    pred = (v == dp.STEGO).astype(int)
    tp = int(np.sum(decided & (pred == 1) & (y == 1)))
    fp = int(np.sum(decided & (pred == 1) & (y == 0)))
    tn = int(np.sum(decided & (pred == 0) & (y == 0)))
    fn = int(np.sum(decided & (pred == 0) & (y == 1)))
    n, n0, n1 = len(y), int(np.sum(y == 0)), int(np.sum(y == 1))
    nd = int(decided.sum())
    out = {
        "n": n, "n_clean": n0, "n_stego": n1, "decided": nd, "abstained": n - nd,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "coverage": wilson(nd, n),
        "selective_error": wilson(fp + fn, nd),
        "fpr": wilson(fp, n0),                      # clean flagged STEGO / all clean
        "fnr": wilson(fn, n1),                      # stego called CLEAN / all stego
        "fpr_among_decided_clean": wilson(fp, fp + tn),
        "fnr_among_decided_stego": wilson(fn, fn + tp),
        "clean_abstention": wilson(int(np.sum(~decided & (y == 0))), n0),
        "stego_abstention": wilson(int(np.sum(~decided & (y == 1))), n1),
        "stego_detected_rate": wilson(tp, n1),
        "clean_correct_rate": wilson(tn, n0),
    }
    if families is not None:
        fam = np.asarray(families)
        out["per_family"] = {}
        for f in FAMILIES:
            m = fam == f
            if not m.any():
                continue
            k = int(m.sum())
            dm = decided & m
            correct = int(np.sum(dm & (pred == y)))
            out["per_family"][f] = {
                "n": k, "coverage": wilson(int(dm.sum()), k),
                "correct": wilson(correct, k), "wrong": wilson(int(dm.sum()) - correct, k),
                "abstained": wilson(k - int(dm.sum()), k),
                "selective_error": wilson(int(dm.sum()) - correct, int(dm.sum())),
            }
    return out


def reason_counts(decisions):
    counts = {}
    for d in decisions:
        for code in d["uncertainty_reasons"]:
            counts[code] = counts.get(code, 0) + 1
    return counts


def calibration_block(val_y, val_s, test_y, test_s, name):
    val_y, test_y = np.asarray(val_y), np.asarray(test_y)
    val_s, test_s = np.asarray(val_s, float), np.asarray(test_s, float)
    out = {"score": name,
           "raw_as_probability": {
               "val": {"brier": compute_brier_score(val_y, val_s), "ece": compute_ece(val_y, val_s)},
               "test": {"brier": compute_brier_score(test_y, test_s), "ece": compute_ece(test_y, test_s)}}}
    for method in ("platt", "isotonic"):
        cal = ProbabilityCalibrator(method).fit(val_s, val_y)
        p = cal.predict_proba(test_s)
        out[method] = {"fitted_on": "val", "params": cal.params,
                       "test": {"brier": compute_brier_score(test_y, p), "ece": compute_ece(test_y, p)}}
    # Reference: always predicting the validation stego rate.
    prior = float(val_y.mean())
    out["constant_prior_baseline"] = {"p": round(prior, 4),
                                      "test_brier": compute_brier_score(test_y, np.full(len(test_y), prior))}
    return out


def pct(cell, digits=1):
    if cell is None:
        return "—"
    p, lo, hi = cell
    return f"{100 * p:.{digits}f}% [{100 * lo:.{digits}f}, {100 * hi:.{digits}f}]"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--components", default="reports/decision_policy")
    ap.add_argument("--out", default="reports/decision_policy")
    ap.add_argument("--alpha", type=float, default=0.01, help="target clean false-alarm rate")
    ap.add_argument("--beta", type=float, default=0.05, help="target stego miss rate")
    ap.add_argument("--fit_mode", choices=("policy", "band"), default="policy",
                    help="count the payload-structure rule while fitting (policy) or not (band)")
    ap.add_argument("--write_policy", default=None, help="write the fitted policy JSON here")
    ap.add_argument("--exclusions", default=None,
                    help="split-hygiene exclusion list for the test subsets (default data/split_exclusions.json)")
    ap.add_argument("--no_exclusions", action="store_true", help="report all test images only")
    args = ap.parse_args(argv)
    exclusions = None if args.no_exclusions else ex.load_exclusions(args.exclusions)

    comp_dir = PROJECT_ROOT / args.components
    out_dir = PROJECT_ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    val, val_meta = load_components(comp_dir, "val")
    test, test_meta = load_components(comp_dir, "test")
    sha = val_meta.get("spatial_model_sha256")
    if sha != test_meta.get("spatial_model_sha256"):
        raise SystemExit("val and test components were scored with different checkpoints")

    for name, rows in (("val", val), ("test", test)):
        # An image whose every tile is near-uniform has no spatial score by design.
        bad = [r["rel_path"] for r in rows
               if (r["spatial"] is None and not r["spatial_not_applicable"]) or r["vote"] is None
               or r["evidence"] is None]
        if bad:
            raise SystemExit(f"{name}: {len(bad)} images lack a component, e.g. {bad[0]}")
        for r in rows:
            r["confidence"] = fused_confidence(r)

    # 1. Score types and calibration ---------------------------------------------------------
    vy = [r["label"] for r in val]
    ty = [r["label"] for r in test]
    calibration = {
        "spatial_dl": calibration_block(vy, [r["spatial"] for r in val], ty,
                                        [r["spatial"] for r in test], "SRNet max-over-tiles softmax"),
        "confidence": calibration_block(vy, [r["confidence"] for r in val], ty,
                                        [r["confidence"] for r in test],
                                        "fused confidence (0.6 spatial + 0.4 classical vote)"),
        "note": ("Calibrated maps are fitted under the validation class mix (25% clean). A "
                 "probability calibrated for that mix is not P(stego) for another prior, and "
                 "monotone calibration does not change which images exceed a threshold."),
    }

    # 2. Abstention thresholds from validation -----------------------------------------------
    val_conf = [r["confidence"] for r in val]
    cut = dp.DEFAULT_PAYLOAD_EVIDENCE_THRESHOLD
    val_rule = [r["evidence"] is not None and r["evidence"] >= cut for r in val]

    def fit(alpha, beta, mode):
        return select_abstention_thresholds(vy, val_conf, alpha=alpha, beta=beta,
                                            rule_positive=val_rule if mode == "policy" else None)

    def make_policy(f, alpha, beta, mode):
        validation = {
            "split": "val", "manifest": val_meta.get("manifest"),
            "n_clean": f["n_clean"], "n_stego": f["n_stego"], "alpha": alpha, "beta": beta,
            "fit_mode": mode,
            "clean_false_alarm_rate": f["clean_false_alarm_rate"],
            "stego_miss_rate": f["stego_miss_rate"],
            "clean_abstention_rate": f["clean_abstention_rate"],
            "stego_abstention_rate": f["stego_abstention_rate"],
            "uncertainty_region_empty": bool(f["crossed"] or f["clean_threshold"] == f["stego_threshold"]),
            "spatial_checkpoint": val_meta.get("spatial_model"),
            # Components extracted before the constant-tile exclusion have no such key.
            "spatial_aggregation": val_meta.get("spatial_aggregation", "max over tiles"),
            "near_uniform_min_fraction": val_meta.get("near_uniform_min_fraction"),
            "fitted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scope": ("in-sample rates on validation images of this project's dataset"
                      + ("; the payload-structure rule counted" if mode == "policy"
                         else "; score band only, payload-structure rule excluded")
                      + "; not a per-image probability of error"),
        }
        return dp.DecisionPolicy(
            name=f"abstain-v1 (val-fitted, {mode} fit, alpha={alpha}, beta={beta})",
            stego_threshold=f["stego_threshold"], clean_threshold=f["clean_threshold"],
            thresholds_source=(
                f"fitted on validation data ({f['n_clean']} clean / {f['n_stego']} stego): "
                f"false-alarm target {alpha:.1%}, miss target {beta:.1%}, conformal (n+1) "
                "correction, " + ("payload-structure rule counted (rates are for the whole "
                                  "policy)" if mode == "policy" else
                                  "payload-structure rule excluded (rates are for the score "
                                  "band alone)")),
            spatial_model_sha256=sha, validation=validation)

    grid = []
    for mode in ("policy", "band"):
        for a in GRID_ALPHA:
            for b in GRID_BETA:
                f = fit(a, b, mode)
                pol = make_policy(f, a, b, mode)
                v_dec = [decide_row(pol, r, sha, r["confidence"])["verdict"] for r in val]
                sm = summarize(vy, v_dec)
                grid.append({"fit_mode": mode, "alpha": a, "beta": b,
                             "stego_threshold": f["stego_threshold"],
                             "clean_threshold": f["clean_threshold"], "crossed": f["crossed"],
                             "val_coverage": sm["coverage"][0],
                             "val_selective_error": sm["selective_error"][0] if sm["selective_error"] else None,
                             "val_fpr": sm["fpr"][0], "val_fnr": sm["fnr"][0],
                             "val_clean_abstention": sm["clean_abstention"][0]})
    other_mode = "band" if args.fit_mode == "policy" else "policy"
    chosen_fit = fit(args.alpha, args.beta, args.fit_mode)
    fitted = make_policy(chosen_fit, args.alpha, args.beta, args.fit_mode)
    alt_fit = fit(args.alpha, args.beta, other_mode)
    alternative = make_policy(alt_fit, args.alpha, args.beta, other_mode)

    # 3. Test comparison on identical images -------------------------------------------------
    legacy = dp.legacy_policy()
    policies = {
        "legacy (0.55/0.35 + payload rule)": (legacy, {}),
        "legacy, no payload rule": (dp.without_payload_rule(legacy), {}),
        "fitted policy (+ payload rule)": (fitted, {}),
        # Diagnostic only: the policy fit counted the rule, so this is not a valid setting.
        "fitted thresholds, payload rule off (diagnostic, invalid setting)": (dp.without_payload_rule(fitted), {}),
        f"alternative: {other_mode} fit (+ payload rule)": (alternative, {}),
        f"alternative: {other_mode} fit, payload rule off": (dp.without_payload_rule(alternative), {}),
        "builtin policy (legacy band + abstention)": (dp.DecisionPolicy(), {}),
        "DEGRADED spatial missing: legacy": (legacy, {"drop_spatial": True}),
        "DEGRADED spatial missing: fitted policy": (fitted, {"drop_spatial": True}),
        "DEGRADED payload check failed: legacy": (legacy, {"payload_failed": True}),
        "DEGRADED payload check failed: fitted policy": (fitted, {"payload_failed": True}),
    }
    fam = [r["family"] for r in test]
    masks = (exclusions.masks([r["rel_path"] for r in test], ty) if exclusions is not None else {})
    results = {}
    per_image = {}
    for name, (pol, scen) in policies.items():
        decisions = []
        for r in test:
            conf = fused_confidence(r, drop_spatial=True) if scen.get("drop_spatial") else r["confidence"]
            decisions.append(decide_row(pol, r, sha, conf, **scen))
        verdicts = [d["verdict"] for d in decisions]
        results[name] = summarize(ty, verdicts, fam)
        results[name]["uncertainty_reasons"] = reason_counts(decisions)
        results[name]["policy"] = {k: v for k, v in pol.to_dict().items() if k != "validation"}
        results[name]["subsets"] = {
            sub: summarize(np.asarray(ty)[m], np.asarray(verdicts)[m], np.asarray(fam)[m])
            for sub, m in masks.items() if sub != ex.ALL}
        per_image[name] = verdicts
    # Legacy as scored by evaluate.py: prediction = 1 only for STEGO_DETECTED.
    leg = per_image["legacy (0.55/0.35 + payload rule)"]
    as_eval = [dp.STEGO if v == dp.STEGO else dp.CLEAN for v in leg]
    results["legacy as scored by evaluate.py (UNCERTAIN -> not stego)"] = summarize(ty, as_eval, fam)

    # Agreement between legacy and fitted policy on the same images.
    fit_v = per_image["fitted policy (+ payload rule)"]
    transitions = {}
    for a, b in zip(leg, fit_v):
        transitions[f"{a} -> {b}"] = transitions.get(f"{a} -> {b}", 0) + 1

    report = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "spatial_checkpoint": {"file": val_meta.get("spatial_model"), "sha256": sha,
                               "device": val_meta.get("device")},
        "val": {"manifest": val_meta.get("manifest"), "n": len(val)},
        "test": {"manifest": test_meta.get("manifest"), "n": len(test)},
        "score_types": {
            "classical": "rule-based consensus vote in {0, 0.5, 1}; ordinal, not a probability",
            "spatial_dl": "softmax of SRNet logits, max over 256 px tiles; uncalibrated",
            "payload_structure": "text evidence E, log10 likelihood-ratio statistic; not a probability",
            "confidence": "0.6 * spatial + 0.4 * classical vote; heuristic decision score",
            "calibrated": "only the Platt/isotonic outputs below, fitted on val, are calibrated "
                          "probabilities, and only for the validation class mix",
        },
        "calibration": calibration,
        "val_grid": grid,
        "chosen": {"alpha": args.alpha, "beta": args.beta, "fit_mode": args.fit_mode,
                   "fit": chosen_fit, "policy": fitted.to_dict()},
        "alternative": {"fit_mode": other_mode, "fit": alt_fit, "policy": alternative.to_dict()},
        "test_results": results,
        "legacy_to_fitted_transitions": transitions,
        "exclusions": exclusions.describe() if exclusions is not None else None,
    }
    (out_dir / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(out_dir / "val_grid.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(grid[0]))
        w.writeheader()
        w.writerows(grid)
    with open(out_dir / "test_decisions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        names = list(per_image)
        w.writerow(["rel_path", "label", "family", "spatial", "vote", "evidence", "confidence", *names])
        for i, r in enumerate(test):
            w.writerow([r["rel_path"], r["label"], r["family"], r["spatial"], r["vote"],
                        r["evidence"], r["confidence"], *[per_image[n][i] for n in names]])
    (out_dir / "summary.md").write_text(render_markdown(report), encoding="utf-8")
    if args.write_policy:
        dp.save_policy(fitted, str(PROJECT_ROOT / args.write_policy))
        print(f"wrote {args.write_policy}")
    print(f"wrote {out_dir / 'summary.md'}, results.json, val_grid.csv, test_decisions.csv")


def render_markdown(rep):
    lines = ["# Decision policy: validation fit and held-out test comparison", "",
             f"Generated {rep['generated_utc']} by `tools/evaluate_decision_policy.py`. "
             f"Spatial checkpoint `{rep['spatial_checkpoint']['file']}` sha256 "
             f"`{rep['spatial_checkpoint']['sha256'][:12]}…`. Val {rep['val']['n']} images "
             f"(`{rep['val']['manifest']}`), test {rep['test']['n']} images "
             f"(`{rep['test']['manifest']}`), full splits, no sampling.", "",
             "## Score types", ""]
    for k, v in rep["score_types"].items():
        lines.append(f"- `{k}`: {v}")
    lines += ["", "## Calibration (fitted on val, scored on test)", "",
              "| Score | Map | Brier (test) | ECE (test) |", "|---|---|---|---|"]
    for key in ("spatial_dl", "confidence"):
        c = rep["calibration"][key]
        lines.append(f"| {c['score']} | raw, read as a probability | "
                     f"{c['raw_as_probability']['test']['brier']} | {c['raw_as_probability']['test']['ece']['ece']} |")
        for m in ("platt", "isotonic"):
            lines.append(f"| | {m} | {c[m]['test']['brier']} | {c[m]['test']['ece']['ece']} |")
        lines.append(f"| | constant val prior {c['constant_prior_baseline']['p']} | "
                     f"{c['constant_prior_baseline']['test_brier']} | — |")
    lines += ["", rep["calibration"]["note"], "",
              "## Validation grid (in-sample on val; used to choose alpha/beta)", "",
              "| fit | alpha | beta | STEGO ≥ | CLEAN < | val coverage | val sel. error | val FPR | val FNR | val clean abstain |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for g in rep["val_grid"]:
        lines.append(f"| {g['fit_mode']} | {g['alpha']} | {g['beta']} | {g['stego_threshold']} | {g['clean_threshold']} | "
                     f"{100 * g['val_coverage']:.1f}% | "
                     f"{'—' if g['val_selective_error'] is None else f'{100 * g['val_selective_error']:.2f}%'} | "
                     f"{100 * g['val_fpr']:.2f}% | {100 * g['val_fnr']:.2f}% | "
                     f"{100 * g['val_clean_abstention']:.1f}% |")
    ch = rep["chosen"]
    alt = rep["alternative"]
    lines += ["", f"Chosen (from val only): {ch['fit_mode']} fit, alpha = {ch['alpha']}, beta = "
                  f"{ch['beta']} → STEGO if confidence ≥ {ch['fit']['stego_threshold']}, CLEAN if < "
                  f"{ch['fit']['clean_threshold']}, else UNCERTAIN (plus the payload rule and the "
                  "abstention conditions). Alternative shown below: "
                  f"{alt['fit_mode']} fit → STEGO ≥ {alt['fit']['stego_threshold']}, CLEAN < "
                  f"{alt['fit']['clean_threshold']}.", "",
              "## Test comparison (same images; Wilson 95% intervals)", "",
              "| Policy | Coverage | Selective error | FPR (of all clean) | FNR (of all stego) | Clean abstain | Stego abstain |",
              "|---|---|---|---|---|---|---|"]
    for name, r in rep["test_results"].items():
        lines.append(f"| {name} | {pct(r['coverage'])} | {pct(r['selective_error'], 2)} | "
                     f"{pct(r['fpr'], 2)} | {pct(r['fnr'], 2)} | {pct(r['clean_abstention'])} | "
                     f"{pct(r['stego_abstention'])} |")
    lines += ["", "Abstentions are neither right nor wrong: FPR = clean images called STEGO "
                  "DETECTED / all clean, FNR = stego images called NO STEGO DETECTED / all "
                  "stego, selective error = wrong / decided.", ""]
    exc = rep.get("exclusions")
    if exc:
        lines += [f"### Split-hygiene subsets (`{exc['file']}`: {exc['leaked_test_covers']} leaked "
                  f"test covers, {exc['two_plane_stego']} two-plane stego images)", "",
                  "| Policy | Subset | n (clean / stego) | Coverage | FPR | FNR |", "|---|---|---|---|---|---|"]
        for name, r in rep["test_results"].items():
            for sub, s in r.get("subsets", {}).items():
                if s["n"]:
                    lines.append(f"| {name} | {sub} | {s['n_clean']} / {s['n_stego']} | {pct(s['coverage'])} | "
                                 f"{pct(s['fpr'], 2)} | {pct(s['fnr'], 2)} |")
        lines += ["", "Subsets: " + "; ".join(f"`{k}` {v}" for k, v in exc["subsets"].items()) + ".", ""]
    lines += [
              "### Per family (test): coverage / wrong among all / abstained", ""]
    fams = [f for f in FAMILIES if f in next(iter(rep["test_results"].values())).get("per_family", {})]
    lines.append("| Policy | " + " | ".join(fams) + " |")
    lines.append("|---|" + "---|" * len(fams))
    for name, r in rep["test_results"].items():
        pf = r.get("per_family", {})
        cells = [f"{100 * pf[f]['coverage'][0]:.1f} / {100 * pf[f]['wrong'][0]:.1f} / "
                 f"{100 * pf[f]['abstained'][0]:.1f}" for f in fams]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", "### Uncertainty reasons (test, count of images)", ""]
    for name, r in rep["test_results"].items():
        if r.get("uncertainty_reasons"):
            lines.append(f"- {name}: " + ", ".join(f"`{k}` {v}" for k, v in sorted(r["uncertainty_reasons"].items())))
    lines += ["", "### Legacy → fitted policy (test, with payload rule)", ""]
    for k, v in sorted(rep["legacy_to_fitted_transitions"].items()):
        lines.append(f"- {k}: {v}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
