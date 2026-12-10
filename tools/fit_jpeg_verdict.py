"""
Fit and check the JPEG verdict rule (policy abstain-v4) for the ALASKA-trained DCTR detector.

Stages (the rules are fixed before any test image is scored):

  score --split val|test   DCTR score of every ALASKA image of that split through the service's
                           own predict_dctr (resumable CSV, serial per worker, CPU only).
  fit                      thresholds from VALIDATION scores only:
                             stego_threshold = smallest t with (1 + #clean >= t)/(n_clean+1) <= ALPHA
                             clean_threshold = for each embedding method, the largest t with
                               (1 + #stego_method < t)/(n_method+1) <= BETA; the smallest of the
                               three, so no method misses more than BETA below it.
                           Writes <out>/fit.json. Nothing from test is read.
  final                    reads fit.json, scores nothing new, evaluates the frozen thresholds on
                           the test CSV once, writes <out>/final.json, and (with
                           --write_policy) adds the JPEG rule to the shipped policy file.
  independent              report-only, after final: clean COCO/DIV2K images (not ALASKA) made
                           into grayscale 512 px quality-75 JPEGs and scored with the frozen
                           thresholds. Nothing is fitted on them.

    python -u tools/fit_jpeg_verdict.py --stage score --split val --workers 4
    python -u tools/fit_jpeg_verdict.py --stage fit
    python -u tools/fit_jpeg_verdict.py --stage score --split test --workers 4
    python -u tools/fit_jpeg_verdict.py --stage final --write_policy
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data", "raw", "alaska_qf75_gray512")
MODEL = os.path.join(ROOT, "models", "jpeg_dctr.npz")
OUT = os.path.join(ROOT, "reports", "jpeg_verdict")
ALPHA, BETA = 0.01, 0.10          # fixed before any scoring
METHODS = ("JUNIWARD", "UERD", "nsF5")
FIELDS = ["rel_path", "label", "method", "cover", "group", "split", "score", "quality",
          "quality_exact", "mode", "width", "height", "error"]


def _score_one(row):
    from app.jpeg_dl.dctr import read_jpeg_luma
    from app.jpeg_dl.dctr_detector import predict_dctr
    path = os.path.join(DATA, row["rel_path"])
    out = dict(row, score="", quality="", quality_exact="", mode="", width="", height="", error="")
    try:
        _, facts = read_jpeg_luma(path)
        res = predict_dctr(path, MODEL)
        out.update(score=res["score"], quality=res["jpeg_quality"], quality_exact=res["quality_exact"],
                   mode=facts["mode"], width=facts["width"], height=facts["height"])
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def read_split(split):
    with open(os.path.join(DATA, "splits.csv"), newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["split"] == split]


def stage_score(split, workers, out_dir, limit=None):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"scores_{split}.csv")
    rows = read_split(split)
    if limit:
        rows = rows[:limit]
    done = set()
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8") as f:
            done = {r["rel_path"] for r in csv.DictReader(f) if not r["error"]}
    todo = [r for r in rows if r["rel_path"] not in done]
    print(f"{split}: {len(rows)} images, {len(done)} already scored, {len(todo)} to do", flush=True)
    new = not os.path.isfile(path) or not done
    start = time.time()
    with open(path, "a" if not new else "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, out in enumerate(ex.map(_score_one, todo, chunksize=8), 1):
                w.writerow(out)
                if i % 500 == 0:
                    f.flush()
                    print(f"  {i}/{len(todo)}  {time.time() - start:.0f} s", flush=True)
    print(f"done in {time.time() - start:.0f} s", flush=True)


def load_scores(split, out_dir):
    rows = []
    with open(os.path.join(out_dir, f"scores_{split}.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    errors = [r for r in rows if r["error"]]
    good = [r for r in rows if not r["error"]]
    expected = len(read_split(split))
    if len(good) != expected:
        raise SystemExit(f"{split}: {len(good)} scored of {expected} images ({len(errors)} errors)")
    return good


def _conformal_hi(clean, alpha):
    """Smallest t with (1 + #clean >= t) / (n + 1) <= alpha (None if unattainable)."""
    clean = np.sort(np.asarray(clean, float))
    n = len(clean)
    if (1 / (n + 1)) > alpha:
        return None
    for t in np.unique(np.r_[clean, clean[-1] + 1e-4]):
        if (1 + (n - np.searchsorted(clean, t, side="left"))) / (n + 1) <= alpha:
            return float(t)


def _conformal_lo(stego, beta):
    """Largest t with (1 + #stego < t) / (n + 1) <= beta."""
    stego = np.sort(np.asarray(stego, float))
    n = len(stego)
    for t in np.unique(np.r_[stego, stego[-1] + 1e-4])[::-1]:
        if (1 + np.searchsorted(stego, t, side="left")) / (n + 1) <= beta:
            return float(t)


def fit(rows):
    clean = [float(r["score"]) for r in rows if r["label"] == "0"]
    hi = _conformal_hi(clean, ALPHA)
    lo_by_method = {}
    for m in METHODS:
        lo_by_method[m] = _conformal_lo([float(r["score"]) for r in rows if r["method"] == m], BETA)
    lo = min(v for v in lo_by_method.values() if v is not None)
    if hi is None:
        raise SystemExit("STEGO side cannot meet alpha on this validation set")
    lo = min(lo, hi)
    return {"alpha": ALPHA, "beta": BETA, "stego_threshold": hi, "clean_threshold": lo,
            "clean_threshold_by_method": lo_by_method, "n_clean": len(clean),
            "n_stego_by_method": {m: sum(1 for r in rows if r["method"] == m) for m in METHODS}}


def evaluate(rows, hi, lo):
    def verdict(s):
        return "STEGO" if s >= hi else ("CLEAN" if s < lo else "UNCERTAIN")

    def block(sel):
        n = len(sel)
        c = {"STEGO": 0, "CLEAN": 0, "UNCERTAIN": 0}
        for r in sel:
            c[verdict(float(r["score"]))] += 1
        return {"n": n, **c}

    clean = [r for r in rows if r["label"] == "0"]
    stego = [r for r in rows if r["label"] == "1"]
    out = {"clean": block(clean), "stego": block(stego),
           "by_method": {m: block([r for r in stego if r["method"] == m]) for m in METHODS}}
    # cover-group bootstrap for the headline rates
    rng = np.random.default_rng(42)
    groups = sorted({r["group"] for r in rows})
    by_group = {g: [r for r in rows if r["group"] == g] for g in groups}
    fa, miss, unc_c, unc_s = [], [], [], []
    for _ in range(1000):
        pick = rng.integers(0, len(groups), len(groups))
        sel = [r for g in pick for r in by_group[groups[g]]]
        c = [float(r["score"]) for r in sel if r["label"] == "0"]
        s = [float(r["score"]) for r in sel if r["label"] == "1"]
        fa.append(np.mean([x >= hi for x in c]))
        miss.append(np.mean([x < lo for x in s]))
        unc_c.append(np.mean([lo <= x < hi for x in c]))
        unc_s.append(np.mean([lo <= x < hi for x in s]))
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    out["bootstrap_95"] = {"clean_false_stego": ci(fa), "stego_called_clean": ci(miss),
                           "clean_uncertain": ci(unc_c), "stego_uncertain": ci(unc_s)}
    return out


def _score_independent(rel):
    from app.jpeg_dl.dctr_detector import predict_dctr
    from app.jpeg_dl.scope_convert import to_scope_jpeg
    try:
        res = predict_dctr(to_scope_jpeg(os.path.join(ROOT, rel)), MODEL)
        return {"rel_path": rel, "score": res["score"], "quality": res["jpeg_quality"],
                "quality_exact": res["quality_exact"], "error": ""}
    except Exception as e:
        return {"rel_path": rel, "score": "", "quality": "", "quality_exact": "", "error": str(e)}


def stage_independent(manifest, workers, out_dir):
    """Report-only: clean images from outside ALASKA, made into in-scope JPEGs, frozen thresholds."""
    with open(os.path.join(out_dir, "fit.json"), encoding="utf-8") as f:
        fitted = json.load(f)
    with open(manifest, newline="", encoding="utf-8") as f:
        rels = [r["rel_path"] for r in csv.DictReader(f) if r["label"] == "0"]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_score_independent, rels, chunksize=8))
    with open(os.path.join(out_dir, "independent_scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    hi, lo = fitted["stego_threshold"], fitted["clean_threshold"]
    res = {"manifest": os.path.relpath(manifest, ROOT).replace("\\", "/"),
           "conversion": __import__("app.jpeg_dl.scope_convert", fromlist=["CONVERSION"]).CONVERSION,
           "thresholds": {"stego_threshold": hi, "clean_threshold": lo}}
    for name, sel in (("all", rows), ("coco", [r for r in rows if "coco" in r["rel_path"]]),
                      ("div2k", [r for r in rows if "div2k" in r["rel_path"].lower()])):
        s = [float(r["score"]) for r in sel if not r["error"]]
        res[name] = {"n": len(s), "errors": len(sel) - len(s),
                     "STEGO": sum(x >= hi for x in s), "CLEAN": sum(x < lo for x in s),
                     "UNCERTAIN": sum(lo <= x < hi for x in s)}
    with open(os.path.join(out_dir, "independent.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["score", "fit", "final", "independent"], required=True)
    p.add_argument("--manifest", default=os.path.join(ROOT, "data", "raw", "independent_clean",
                                                      "manifest_ext_val.csv"))
    p.add_argument("--split", choices=["val", "test"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out", default=OUT)
    p.add_argument("--write_policy", action="store_true")
    a = p.parse_args()
    if a.stage == "score":
        if not a.split:
            p.error("--split is required for --stage score")
        stage_score(a.split, a.workers, a.out, a.limit)
        return
    if a.stage == "independent":
        stage_independent(a.manifest, a.workers, a.out)
        return
    if a.stage == "fit":
        res = fit(load_scores("val", a.out))
        val_eval = evaluate(load_scores("val", a.out), res["stego_threshold"], res["clean_threshold"])
        res["val_in_sample"] = val_eval
        with open(os.path.join(a.out, "fit.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2))
        return
    fit_path = os.path.join(a.out, "fit.json")
    with open(fit_path, encoding="utf-8") as f:
        fitted = json.load(f)
    final_path = os.path.join(a.out, "final.json")
    if os.path.isfile(final_path) and not a.write_policy:
        raise SystemExit("final.json exists: the test split is scored once; refusing to recompute")
    rows = load_scores("test", a.out)
    res = evaluate(rows, fitted["stego_threshold"], fitted["clean_threshold"])
    res["thresholds"] = {k: fitted[k] for k in ("stego_threshold", "clean_threshold", "alpha", "beta")}
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    if a.write_policy:
        write_policy(fitted, res)


def _val_rates(fitted):
    v = fitted["val_in_sample"]
    return {"n_clean": v["clean"]["n"], "n_stego": v["stego"]["n"],
            "clean_above_stego_line": round(v["clean"]["STEGO"] / v["clean"]["n"], 6),
            "stego_miss_rate": round(v["stego"]["CLEAN"] / v["stego"]["n"], 6),
            "clean_uncertain_rate": round(v["clean"]["UNCERTAIN"] / v["clean"]["n"], 6)}


def _independent_summary():
    path = os.path.join(OUT, "independent.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    return {k: res[k] for k in ("manifest", "conversion", "all", "coco", "div2k")}


def write_policy(fitted, final):
    from app.ensemble import decision_policy as dp
    from app.jpeg_dl.dctr_detector import load_model
    path = os.path.join(ROOT, "models", "decision_policy.json")
    policy, problem = dp.load_policy(path)
    if problem:
        raise SystemExit(problem)
    model = load_model(MODEL)
    new = dp.with_overrides(
        policy,
        name="abstain-v4 (abstain-v3 pixel rules; DCTR score can say CLEAN for grayscale quality-75 512 px JPEGs, never STEGO)",
        jpeg_decides_stego=False,
        jpeg_stego_threshold=fitted["stego_threshold"], jpeg_clean_threshold=fitted["clean_threshold"],
        jpeg_model_sha256=model.sha256,
        jpeg_scope={"mode": "L", "quality": 75, "width": 512, "height": 512},
        jpeg_validation={
            "fitted_on": "ALASKA val split (2,703 covers x J-UNIWARD, UERD, nsF5 at 0.4 bpnzAC)",
            "alpha": fitted["alpha"], "beta": fitted["beta"],
            "val_in_sample": _val_rates(fitted),
            "clean_threshold_by_method": fitted["clean_threshold_by_method"],
            "test_once": {k: final[k] for k in ("clean", "stego", "by_method", "bootstrap_95")},
            "independent_clean": _independent_summary(),
            "jpeg_decides_stego": "false: the independent clean check crossed the STEGO line on 10.6% "
                                  "(127 / 1,200) vs 0.74% on ALASKA test, so a high score gives UNCERTAIN",
            "scope": "grayscale JPEG, exact IJG quality 75, 512x512; class-conditional rates on ALASKA; "
                     "independent clean JPEGs measured (report-only), independent stego JPEGs not"})
    dp.save_policy(new, path)
    print("policy written:", path)


if __name__ == "__main__":
    main()
