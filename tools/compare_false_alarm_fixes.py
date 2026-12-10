"""
Compare pre-registered fixes for false alarms on independent clean images, choose one on
an external validation half, then (separate stage) run one frozen final check.

Data (all components from tools/extract_decision_components.py, run2 SRNet):
  external fit / val  COCO val2017 + DIV2K HR clean images, 1,200 + 1,200
                      (tools/prepare_external_clean.py; no overlap with NINJA or the project data)
  project val         8,000 images (2,000 clean / 6,000 stego), constraints only
  final (frozen)      project test / test_b64 / test_zip (de-leaked subsets reported), the
                      NINJA covers (independent clean, never used before this stage), the
                      synthetic evasion set and the upscaled val copies (report only)

Every verdict goes through fuse_scores + decision_policy.decide with the shipped policy
(models/decision_policy.json), the code path of POST /analyze. A candidate only adds its
change. Resampling evidence is computed from the pixels for every image used here.

Candidates (fixed before the first run):
  baseline  shipped policy
  C1        a STEGO verdict from the score band alone becomes UNCERTAIN; payload rule unchanged
  C2        the classical vote counts only when the SRNet score >= g (else vote 0),
            g in {0.1, ..., 0.9, never}
  C3        JPEG-blocking score >= tau -> out of scope: UNCERTAIN unless the payload rule fires;
            tau = smallest 0.01 step above the maximum score on all project val images
  C4        band threshold raised to T (no uncertainty region, as shipped),
            T in {0.50, 0.55, ..., 1.00, never}

Constraints (project val): stego STEGO -> CLEAN transitions vs baseline <= 0.1% of stego
(6 of 6,000); clean false STEGO not above baseline.
Fitting (C2, C4, external fit half): among grid values meeting the constraints, the fewest
false STEGO; ties -> the value closest to the shipped policy.
Selection (external val half): among candidates meeting the constraints, the fewest false
STEGO; ties -> baseline, then C1, then fewer parameters, then name.

  .venv/Scripts/python tools/compare_false_alarm_fixes.py --stage select --workers 8
  .venv/Scripts/python tools/compare_false_alarm_fixes.py --stage final  --workers 8
"""

import argparse
import csv
import dataclasses
import json
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ensemble import decision_policy as dp  # noqa: E402
from app.ensemble.fusion import CLASSICAL_VOTE, FUSION_WEIGHTS, fuse_scores  # noqa: E402
from app.ensemble.resampling import resampling_evidence  # noqa: E402
from app.evaluation import exclusions as ex  # noqa: E402
from app.robustness.payload import load_rgb  # noqa: E402

OUT = PROJECT_ROOT / "reports" / "false_alarm_fix"
EXT = PROJECT_ROOT / "reports" / "independent_clean" / "external" / "components"
NU = PROJECT_ROOT / "reports" / "near_uniform_tiles" / "components"
SH = PROJECT_ROOT / "reports" / "split_hygiene" / "components"
PR = PROJECT_ROOT / "reports" / "promotion_robust"
NINJA_PER_IMAGE = PROJECT_ROOT / "reports" / "independent_clean" / "ninja_covers_png" / "per_image.csv"
NINJA_ROOT = PROJECT_ROOT / "jpeg dataset" / "NINJA"

G_GRID = [round(0.1 * i, 1) for i in range(1, 10)] + ["never"]
T_GRID = [round(0.50 + 0.05 * i, 2) for i in range(11)] + ["never"]
MAX_STEGO_TO_CLEAN = 0.001
PARAMS = {"baseline": 0, "C1": 0, "C2": 1, "C3": 1, "C4": 1}
TIE_ORDER = ["baseline", "C1", "C2", "C3", "C4"]
BLOCK_EPS = 0.25


# --- pixel features ---------------------------------------------------------------------------

def blockiness(rgb: np.ndarray) -> float:
    """JPEG 8 x 8 blocking: per axis, (largest phase mean |difference| + eps) / (median + eps)
    over the 8 phases of adjacent-pixel differences; the score is the smaller of the two axes."""
    y = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114 if rgb.ndim == 3 else rgb.astype(float)
    y = np.asarray(y, dtype=np.float64)

    def axis(diff):  # diff[..., k] = difference between positions k and k + 1
        m = diff.mean(axis=0)
        phase = (np.arange(m.size) + 1) % 8
        means = np.array([m[phase == p].mean() for p in range(8) if np.any(phase == p)])
        return float((means.max() + BLOCK_EPS) / (np.median(means) + BLOCK_EPS))

    if min(y.shape) < 16:
        return float("nan")
    return min(axis(np.abs(np.diff(y, axis=1))), axis(np.abs(np.diff(y, axis=0)).T))


def _pixel_one(path):
    try:
        rgb = load_rgb(path)
        r = resampling_evidence(rgb)
        return {"resampling_score": r.get("score"), "resampling_pattern": r.get("pattern"),
                "blockiness": round(blockiness(rgb), 6), "pixel_error": ""}
    except Exception as e:
        return {"resampling_score": None, "resampling_pattern": None, "blockiness": None,
                "pixel_error": f"{type(e).__name__}: {e}"}


def pixel_features(name, rel_paths, workers):
    """Cached per set: resampling evidence and blockiness for each image path."""
    cache = OUT / f"pixel_{name}.csv"
    done = {}
    if cache.is_file():
        with open(cache, newline="", encoding="utf-8") as f:
            done = {r["rel_path"]: r for r in csv.DictReader(f)}
    todo = [p for p in rel_paths if p not in done]
    if todo:
        print(f"pixel features {name}: {len(todo)} images", flush=True)
        paths = [str(_resolve(p)) for p in todo]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for p, res in zip(todo, pool.map(_pixel_one, paths, chunksize=8)):
                done[p] = {"rel_path": p, **res}
        with open(cache, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["rel_path", "resampling_score", "resampling_pattern",
                                               "blockiness", "pixel_error"])
            w.writeheader()
            w.writerows(done[p] for p in sorted(done))
    return {p: done[p] for p in rel_paths}


def _resolve(rel):
    p = Path(str(rel).replace("\\", "/"))
    return p if p.is_absolute() else PROJECT_ROOT / p


# --- components -------------------------------------------------------------------------------

def _f(v):
    if v in (None, ""):
        return None
    x = float(v)
    return x if math.isfinite(x) else None


def load_components(classical_csv, spatial_csv):
    def read(p):
        with open(p, newline="", encoding="utf-8") as f:
            return {r["rel_path"]: r for r in csv.DictReader(f)}
    cl, sp = read(classical_csv), read(spatial_csv)
    if set(cl) != set(sp):
        raise SystemExit(f"{classical_csv} and {spatial_csv} list different images")
    rows = []
    for k in sorted(cl):
        c, s = cl[k], sp[k]
        rows.append({"rel_path": k, "label": int(c["label"]), "family": c.get("algorithm"),
                     "height": int(c.get("height") or 512), "width": int(c.get("width") or 512),
                     "vote": _f(c["classical_vote"]), "evidence": _f(c["payload_evidence"]),
                     "payload_error": c.get("payload_error") or None,
                     "spatial": _f(s["spatial_score"]), "spatial_na": s.get("spatial_not_applicable") or None})
    return rows


def ninja_rows():
    """NINJA covers from the 2026-10-22 analyze run (decoded pixels, as PNG)."""
    with open(NINJA_PER_IMAGE, newline="", encoding="utf-8") as f:
        recs = list(csv.DictReader(f))
    rows = []
    for r in recs:
        rows.append({"rel_path": f"jpeg dataset/NINJA/{r['rel_path']}", "label": 0, "family": r["category"],
                     "height": int(r["height"]), "width": int(r["width"]),
                     "vote": CLASSICAL_VOTE.get(r["classical"]), "evidence": _f(r["payload_evidence"]),
                     "payload_error": None, "spatial": _f(r["spatial"]), "spatial_na": None,
                     "recorded_verdict": r["verdict"],
                     "resampling_score": 1.0 if r["resampling_flagged"] == "True" else 0.0})
    return rows


# --- decisions --------------------------------------------------------------------------------

def decide_row(policy, row, cand, param=None, tau=None):
    s, vote = row["spatial"], row["vote"]
    if cand == "C2" and vote:
        if param == "never" or s is None or s < param:
            vote = 0.0
    conf = fuse_scores({"classical": vote, "spatial_dl": s, "jpeg_dl": None}, FUSION_WEIGHTS)["confidence"]
    pol = policy
    if cand == "C4" and param != "never":
        pol = dataclasses.replace(policy, stego_threshold=param, clean_threshold=param)
    d = dp.decide(pol, confidence=conf,
                  branch_scores={"classical": vote, "spatial_dl": s, "jpeg_dl": None},
                  payload={"applicable": True, "evidence": row["evidence"], "error": row["payload_error"]},
                  image_size={"height": row["height"], "width": row["width"]},
                  resampling={"score": row.get("resampling_score")},
                  spatial_not_applicable=row["spatial_na"],
                  spatial_model_sha256=policy.spatial_model_sha256)
    verdict, rule = d["verdict"], d["rule"]
    band_stego = verdict == dp.STEGO and rule == "score_band"
    if cand == "C1" and band_stego:
        verdict, rule = dp.UNCERTAIN, "band_only"
    if cand == "C4" and param == "never" and band_stego:
        verdict, rule = dp.CLEAN, "score_band"
    if cand == "C3" and row.get("blockiness") is not None and tau is not None and row["blockiness"] >= tau:
        if rule != "payload_override":
            verdict, rule = dp.UNCERTAIN, "jpeg_history"
    return verdict, rule


def verdicts(policy, rows, cand, param=None, tau=None):
    return [decide_row(policy, r, cand, param, tau) for r in rows]


def counts(rows, vs, base=None):
    out = {"n": len(rows), "clean": {"n": 0, "STEGO_DETECTED": 0, "UNCERTAIN": 0, "CLEAN": 0},
           "stego": {"n": 0, "STEGO_DETECTED": 0, "UNCERTAIN": 0, "CLEAN": 0}}
    for r, (v, _) in zip(rows, vs):
        k = "clean" if r["label"] == 0 else "stego"
        out[k]["n"] += 1
        out[k][v] += 1
    if base is not None:
        out["stego_STEGO_to_CLEAN"] = sum(1 for r, (b, _), (v, _) in zip(rows, base, vs)
                                          if r["label"] == 1 and b == dp.STEGO and v == dp.CLEAN)
        out["stego_STEGO_to_UNCERTAIN"] = sum(1 for r, (b, _), (v, _) in zip(rows, base, vs)
                                              if r["label"] == 1 and b == dp.STEGO and v == dp.UNCERTAIN)
    out["rules_for_false_stego"] = dict(Counter(rl for r, (v, rl) in zip(rows, vs)
                                                if r["label"] == 0 and v == dp.STEGO))
    return out


def meets(pv_counts, pv_base):
    limit = math.floor(MAX_STEGO_TO_CLEAN * pv_base["stego"]["n"])
    return (pv_counts["stego_STEGO_to_CLEAN"] <= limit
            and pv_counts["clean"]["STEGO_DETECTED"] <= pv_base["clean"]["STEGO_DETECTED"])


def attach_pixels(rows, name, workers):
    feats = pixel_features(name, [r["rel_path"] for r in rows], workers)
    bad = [p for p, f in feats.items() if f["pixel_error"]]
    if bad:
        raise SystemExit(f"{name}: {len(bad)} images failed the pixel pass, e.g. {bad[0]}")
    for r in rows:
        f = feats[r["rel_path"]]
        r["resampling_score"] = _f(f["resampling_score"])
        r["blockiness"] = _f(f["blockiness"])
    return rows


def pct(k, n):
    return f"{k} / {n} ({100 * k / n:.2f}%)" if n else "—"


# --- stages -----------------------------------------------------------------------------------

def stage_select(policy, workers):
    fit = attach_pixels(load_components(EXT / "components_ext_fit_classical.csv",
                                        EXT / "components_ext_fit_spatial.csv"), "ext_fit", workers)
    val = attach_pixels(load_components(EXT / "components_ext_val_classical.csv",
                                        EXT / "components_ext_val_spatial.csv"), "ext_val", workers)
    pv = attach_pixels(load_components(NU / "components_val_classical.csv", NU / "components_val_spatial.csv"),
                       "project_val", workers)
    dataset = lambda r: "div2k" if "/div2k/" in r["rel_path"] else "coco_val2017"  # noqa: E731

    tau_max = max(r["blockiness"] for r in pv if r["blockiness"] is not None)
    tau = math.floor(tau_max * 100 + 1e-9) / 100 + 0.01
    pv_base_v = verdicts(policy, pv, "baseline")
    pv_base = counts(pv, pv_base_v, pv_base_v)

    def evaluate(cand, param=None):
        v_pv = verdicts(policy, pv, cand, param, tau)
        c_pv = counts(pv, v_pv, pv_base_v)
        return {"project_val": c_pv, "meets_constraints": meets(c_pv, pv_base),
                "fit": counts(fit, verdicts(policy, fit, cand, param, tau)),
                "val": counts(val, verdicts(policy, val, cand, param, tau))}

    grids = {}
    chosen = {"baseline": None, "C1": None, "C3": tau}
    for cand, grid in (("C2", G_GRID), ("C4", T_GRID)):
        res = []
        for p in grid:
            e = evaluate(cand, p)
            res.append({"param": p, "meets_constraints": e["meets_constraints"],
                        "fit_false_stego": e["fit"]["clean"]["STEGO_DETECTED"],
                        "project_val_stego_to_clean": e["project_val"]["stego_STEGO_to_CLEAN"],
                        "project_val_clean_false_stego": e["project_val"]["clean"]["STEGO_DETECTED"]})
        ok = [r for r in res if r["meets_constraints"]]
        # Grid order runs from the shipped policy outwards, so the first minimum is the closest.
        chosen[cand] = min(ok, key=lambda r: r["fit_false_stego"])["param"] if ok else None
        grids[cand] = res

    results = {}
    for cand in TIE_ORDER:
        if cand in ("C2", "C4") and chosen[cand] is None:
            results[cand] = {"param": None, "note": "no grid value met the project-val constraints"}
            continue
        e = evaluate(cand, chosen[cand])
        e["param"] = chosen[cand]
        e["val_by_dataset"] = {ds: counts([r for r in val if dataset(r) == ds],
                                          verdicts(policy, [r for r in val if dataset(r) == ds], cand, chosen[cand], tau))
                               for ds in ("coco_val2017", "div2k")}
        results[cand] = e
    eligible = [c for c in TIE_ORDER if results[c].get("meets_constraints")]
    selected = min(eligible, key=lambda c: (results[c]["val"]["clean"]["STEGO_DETECTED"],
                                            TIE_ORDER.index(c) if c in ("baseline", "C1") else 2,
                                            PARAMS[c], c))
    rep = {"stage": "select", "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "policy": {"name": policy.name, "threshold": policy.stego_threshold},
           "sets": {"ext_fit": len(fit), "ext_val": len(val), "project_val": len(pv)},
           "c3_tau": {"tau": tau, "project_val_max_blockiness": tau_max},
           "grids": grids, "candidates": results, "selected": selected,
           "selected_param": results[selected].get("param"),
           "rules": __doc__.split("Candidates")[1].split("  .venv")[0].strip()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    (OUT / "selection.md").write_text(render_select(rep), encoding="utf-8")
    print(render_select(rep))


def render_select(rep):
    L = ["# False-alarm fix: candidate comparison (fit / validation halves only)", "",
         f"Run {rep['run_utc']}. Policy `{rep['policy']['name']}`. External fit {rep['sets']['ext_fit']}, "
         f"val {rep['sets']['ext_val']} clean images (COCO val2017 + DIV2K); project val {rep['sets']['project_val']}. "
         f"C3 tau = {rep['c3_tau']['tau']} (project val max blockiness {rep['c3_tau']['project_val_max_blockiness']:.4f}).", "",
         "| Candidate | Param | Constraints | Fit false STEGO | **Val false STEGO** | Val UNCERTAIN | Val CLEAN | "
         "Project val: stego STEGO→CLEAN / →UNCERTAIN | Project val clean: STEGO / UNCERTAIN |",
         "|---|---|---|---|---|---|---|---|---|"]
    for c, e in rep["candidates"].items():
        if e.get("param") is None and c in ("C2", "C4"):
            L.append(f"| {c} | — | not met | — | — | — | — | — | — |")
            continue
        f, v, p = e["fit"]["clean"], e["val"]["clean"], e["project_val"]
        L.append(f"| {c} | {e['param']} | {'met' if e['meets_constraints'] else 'NOT met'} | "
                 f"{pct(f['STEGO_DETECTED'], f['n'])} | **{pct(v['STEGO_DETECTED'], v['n'])}** | "
                 f"{pct(v['UNCERTAIN'], v['n'])} | {pct(v['CLEAN'], v['n'])} | "
                 f"{p['stego_STEGO_to_CLEAN']} / {p['stego_STEGO_to_UNCERTAIN']} | "
                 f"{p['clean']['STEGO_DETECTED']} / {p['clean']['UNCERTAIN']} |")
    L += ["", f"**Selected (pre-set rule, validation half): {rep['selected']}** (param {rep['selected_param']}).", "",
          "## Validation half by dataset (false STEGO / UNCERTAIN)", "", "| Candidate | COCO val2017 | DIV2K |", "|---|---|---|"]
    for c, e in rep["candidates"].items():
        if "val_by_dataset" not in e:
            continue
        cells = [f"{pct(e['val_by_dataset'][d]['clean']['STEGO_DETECTED'], e['val_by_dataset'][d]['clean']['n'])} / "
                 f"{e['val_by_dataset'][d]['clean']['UNCERTAIN']}" for d in ("coco_val2017", "div2k")]
        L.append(f"| {c} | " + " | ".join(cells) + " |")
    L += ["", "## Remaining false STEGO on the validation half, by rule", ""]
    for c, e in rep["candidates"].items():
        if "val" in e:
            L.append(f"- {c}: {e['val']['rules_for_false_stego'] or 'none'}")
    L += ["", "## Fitting grids (fit half; first minimum among values meeting the constraints)", ""]
    for c, g in rep["grids"].items():
        L.append(f"- {c}: " + "; ".join(f"{r['param']}: fit {r['fit_false_stego']}"
                                        f"{'' if r['meets_constraints'] else ' (constraints not met)'}" for r in g))
    return "\n".join(L) + "\n"


def stage_final(policy, workers):
    sel = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    cand, param, tau = sel["selected"], sel["selected_param"], sel["c3_tau"]["tau"]
    exc = ex.load_exclusions(required=True)
    sets = {}
    sets["project_test"] = load_components(NU / "components_test_classical.csv", NU / "components_test_spatial.csv")
    for s in ("test_b64", "test_zip"):
        sets[f"project_{s}"] = load_components(SH / f"components_{s}_classical.csv", SH / f"components_{s}_spatial.csv")
    sets["evasion_synthetic"] = load_components(PR / "synthetic_test" / "components_classical.csv",
                                                PR / "synthetic_test" / "components_spatial_run2.csv")
    sets["upscaled_val_copies"] = load_components(PR / "upscaled_val" / "components_classical.csv",
                                                  PR / "upscaled_val" / "components_spatial_run2.csv")
    for name in list(sets):
        attach_pixels(sets[name], name, workers)
    ninja = ninja_rows()
    if cand == "C3":
        feats = pixel_features("ninja_covers", [r["rel_path"] for r in ninja], workers)
        for r in ninja:
            r["blockiness"] = _f(feats[r["rel_path"]]["blockiness"])
    sets["ninja_covers"] = ninja

    out = {"stage": "final", "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "selected": cand, "param": param, "sets": {}}
    for name, rows in sets.items():
        base = verdicts(policy, rows, "baseline")
        new = verdicts(policy, rows, cand, param, tau)
        entry = {"baseline": counts(rows, base, base), "selected": counts(rows, new, base)}
        if name.startswith("project_"):
            masks = exc.masks([r["rel_path"] for r in rows], [r["label"] for r in rows])
            m = masks[ex.DELEAKED]
            sub = [r for r, k in zip(rows, m) if k]
            entry["deleaked"] = {"baseline": counts(sub, [b for b, k in zip(base, m) if k], [b for b, k in zip(base, m) if k]),
                                 "selected": counts(sub, [v for v, k in zip(new, m) if k], [b for b, k in zip(base, m) if k])}
        if name == "ninja_covers":
            entry["offline_baseline_matches_recorded"] = sum(
                1 for r, (b, _) in zip(rows, base) if b == r["recorded_verdict"])
        if name == "evasion_synthetic":
            fam = Counter()
            for r, (v, _) in zip(rows, new):
                if r["label"] == 1:
                    fam[(r["family"], v)] += 1
            entry["selected_stego_by_variant"] = {f"{k[0]}:{k[1]}": n for k, n in sorted(fam.items())}
        out["sets"][name] = entry
    t = out["sets"]["project_test"]["deleaked"]["selected"]
    out["acceptance"] = {
        "project_test_deleaked_false_stego": t["clean"]["STEGO_DETECTED"],
        "project_test_deleaked_missed_as_clean": t["stego"]["CLEAN"],
        "passes": t["clean"]["STEGO_DETECTED"] == 0 and t["stego"]["CLEAN"] <= 1,
        "rule": "project test (de-leaked): 0 false STEGO and <= 1 stego called CLEAN"}
    (OUT / "final.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "sets"}, indent=2))
    for name, e in out["sets"].items():
        b, s = e["baseline"], e["selected"]
        print(f"{name:22s} clean n {s['clean']['n']:5d}: STEGO {b['clean']['STEGO_DETECTED']} -> {s['clean']['STEGO_DETECTED']}, "
              f"UNCERTAIN {b['clean']['UNCERTAIN']} -> {s['clean']['UNCERTAIN']} | stego n {s['stego']['n']:5d}: "
              f"STEGO {b['stego']['STEGO_DETECTED']} -> {s['stego']['STEGO_DETECTED']}, CLEAN {b['stego']['CLEAN']} -> "
              f"{s['stego']['CLEAN']}, UNCERTAIN {b['stego']['UNCERTAIN']} -> {s['stego']['UNCERTAIN']}"
              + (f" | offline baseline = recorded {e['offline_baseline_matches_recorded']}/{s['n']}" if "offline_baseline_matches_recorded" in e else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("select", "final"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # report tables use arrows; Windows consoles default to cp1252
    policy, problem = dp.load_policy(dp.policy_path(PROJECT_ROOT))
    if problem:
        raise SystemExit(f"shipped policy problem: {problem}")
    (stage_select if args.stage == "select" else stage_final)(policy, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
