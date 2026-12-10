"""
Train and evaluate the display-only DCTR JPEG detector on the NINJA dataset.

Rules fixed before the first run (the test split is never used to choose anything):

1. Sources: a source image is <category>/<stem>; all its versions (3 qualities x cover +
   J-MiPOD + J-UNIWARD + UERD) stay in one split. Sources whose QF90 covers are perceptual
   near-duplicates (pHash <= 6 of 64 bits and PSNR >= 30 dB, the split-hygiene rule) are
   merged into one group first.
2. Split: groups shuffled with seed 42 within each category, 60 / 20 / 20 % train / val /
   test by group count.
3. Features: DCTR (app/jpeg_dl/dctr.py), centred crop of at most 1024 x 1024 on the grid.
4. Classifier: L2 logistic regression, class_weight "balanced", features standardised on
   train, features constant in train dropped. Candidates: one global model or one model
   per quality, C in {1e-4, 1e-3, 1e-2, 1e-1, 1}; chosen by validation ROC-AUC (ties: the
   global model, then the smaller C). Fitted on train only.
5. Threshold: minimum validation P_E = (FPR + FNR) / 2, ties to the higher threshold. Frozen.
6. Test: reported once with the frozen model and threshold: overall, per embedding method,
   per quality, per method x quality, per category; cluster-bootstrap 95% intervals over
   source groups (1,000 resamples, seed 42); majority-class baseline.

  .venv/Scripts/python tools/train_jpeg_dctr.py --workers 8
      [--ninja "jpeg dataset/NINJA"] [--out reports/jpeg_dctr] [--model_out models/jpeg_dctr.npz]

Features are cached in <out>/features.npz (keyed by file SHA-256) so a re-run skips them.
"""

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import split_hygiene as sh  # noqa: E402
from app.jpeg_dl import dctr  # noqa: E402
from app.jpeg_dl import dctr_detector as det  # noqa: E402

METHODS = ("JMIPOD", "JUNIWARD", "UERD")
QUALITIES = (70, 80, 90)
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
SPLIT_FRACTIONS = (0.6, 0.2, 0.2)
SEED = 42
BOOTSTRAPS = 1000
MAX_SIDE = dctr.DEFAULT_MAX_SIDE


# --- inventory and splits -------------------------------------------------------------------

def inventory(ninja: Path):
    """One record per JPEG under Raw/: rel path, label, method, quality, category, source."""
    raw = ninja / "Raw"
    items = []
    for p in sorted(raw.rglob("*.jpg")):
        parts = p.relative_to(raw).parts
        if parts[0] == "Cover":
            label, method, qf, cat = 0, "cover", parts[1], parts[2]
        elif parts[0] == "Stego":
            label, method, qf, cat = 1, parts[1], parts[2], parts[3]
        else:
            continue
        items.append({"rel_path": p.relative_to(ninja).as_posix(), "label": label, "method": method,
                      "quality": int(qf.replace("QF", "")), "category": cat,
                      "source": f"{cat}/{p.stem}"})
    covers = {(r["source"], r["quality"]) for r in items if r["label"] == 0}
    orphans = [r["rel_path"] for r in items if r["label"] == 1 and (r["source"], r["quality"]) not in covers]
    if orphans:
        raise SystemExit(f"{len(orphans)} stego files have no cover, e.g. {orphans[0]}")
    return items


def near_duplicate_groups(ninja: Path, items):
    """Union of sources whose QF90 covers are confirmed near duplicates; (group map, pairs)."""
    covers = sorted({r["source"]: r for r in items if r["label"] == 0 and r["quality"] == 90}.items())
    hashes, arrays = [], {}
    for src, r in covers:
        with Image.open(ninja / r["rel_path"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        hashes.append(sh.perceptual_hash(rgb))
        arrays[src] = rgb
    h = np.array(hashes, dtype=np.uint64)
    parent = {src: src for src, _ in covers}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    pairs = []
    for i, (src, _) in enumerate(covers):
        d = sh.hamming_to_many(int(h[i]), h[i + 1:])
        for j in np.flatnonzero(d <= sh.PHASH_CANDIDATE_MAX_DISTANCE).tolist():
            other = covers[i + 1 + j][0]
            value = sh.psnr(arrays[src], arrays[other])
            confirmed = bool(value >= sh.NEAR_DUPLICATE_MIN_PSNR_DB)
            pairs.append({"a": src, "b": other, "phash_distance": int(d[j]),
                          "psnr_db": None if np.isinf(value) else round(float(value), 2), "confirmed": confirmed})
            if confirmed:
                parent[find(src)] = find(other)
    return {src: find(src) for src, _ in covers}, pairs


def make_splits(groups):
    """group id -> split, stratified by the category of the group's representative."""
    by_cat = defaultdict(list)
    for g in sorted(set(groups.values())):
        by_cat[g.split("/")[0]].append(g)
    rng = random.Random(SEED)
    split_of = {}
    for cat in sorted(by_cat):
        gs = by_cat[cat]
        rng.shuffle(gs)
        n = len(gs)
        n_train = round(SPLIT_FRACTIONS[0] * n)
        n_val = round(SPLIT_FRACTIONS[1] * n)
        for i, g in enumerate(gs):
            split_of[g] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return split_of


# --- features -------------------------------------------------------------------------------

def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _extract(args):
    path, = args
    t0 = time.perf_counter()
    feats, facts = dctr.dctr_features(path, max_side=MAX_SIDE)
    return feats, facts, time.perf_counter() - t0


def extract_all(ninja: Path, items, cache: Path, workers: int):
    shas = [_file_sha(ninja / r["rel_path"]) for r in items]
    cached = {}
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as z:
            if int(z["max_side"]) == MAX_SIDE:
                for s, f, q, sec in zip(z["sha256"].tolist(), z["features"], z["quality"].tolist(), z["seconds"].tolist()):
                    cached[s] = (f, q, sec)
    todo = [i for i, s in enumerate(shas) if s not in cached]
    print(f"features: {len(items) - len(todo)} cached, {len(todo)} to extract", flush=True)
    if todo:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for n, (i, (feats, facts, sec)) in enumerate(zip(todo, pool.map(
                    _extract, [(str(ninja / items[i]["rel_path"]),) for i in todo], chunksize=4)), 1):
                cached[shas[i]] = (feats, facts["quality"], sec)
                if n % 200 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)}  {time.time() - t0:.0f} s", flush=True)
        np.savez(cache, sha256=np.array(shas), features=np.stack([cached[s][0] for s in shas]),
                 quality=np.array([cached[s][1] for s in shas]), seconds=np.array([cached[s][2] for s in shas]),
                 max_side=np.int64(MAX_SIDE))
    X = np.stack([cached[s][0] for s in shas]).astype(np.float64)
    q = np.array([cached[s][1] for s in shas])
    sec = np.array([cached[s][2] for s in shas])
    return X, q, sec, shas


# --- metrics --------------------------------------------------------------------------------

def binary_metrics(y, scores, threshold):
    y = np.asarray(y)
    s = np.asarray(scores)
    pred = (s >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    fpr = fp / n0 if n0 else None
    fnr = fn / n1 if n1 else None
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / n1 if n1 else None
    out = {"n_cover": n0, "n_stego": n1, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
           "auc": float(roc_auc_score(y, s)) if n0 and n1 else None,
           "fpr": fpr, "fnr": fnr, "tpr": rec, "precision": prec,
           "f1": (2 * prec * rec / (prec + rec)) if prec and rec else 0.0 if prec is not None and rec is not None else None,
           "accuracy": (tp + tn) / len(y) if len(y) else None,
           "p_e": (fpr + fnr) / 2 if fpr is not None and fnr is not None else None,
           "majority_baseline_accuracy": max(n0, n1) / len(y) if len(y) else None}
    out["balanced_accuracy"] = None if out["p_e"] is None else 1 - out["p_e"]
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}


def min_pe_threshold(y, scores):
    y = np.asarray(y)
    s = np.asarray(scores)
    best = None
    for t in np.unique(np.concatenate([s, [1.0 + 1e-9]])):
        pred = s >= t
        fpr = float((pred & (y == 0)).sum() / max(1, (y == 0).sum()))
        fnr = float((~pred & (y == 1)).sum() / max(1, (y == 1).sum()))
        pe = (fpr + fnr) / 2
        if best is None or pe < best[0] - 1e-12 or (abs(pe - best[0]) <= 1e-12 and t > best[1]):
            best = (pe, float(t))
    return best[1], best[0]


def cluster_bootstrap(y, scores, groups, threshold, seed=SEED, reps=BOOTSTRAPS):
    """95% intervals of AUC, P_E, FPR, TPR resampling source groups with replacement."""
    y, scores, groups = np.asarray(y), np.asarray(scores), np.asarray(groups)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    vals = defaultdict(list)
    for _ in range(reps):
        pick = np.concatenate([idx_by[g] for g in rng.choice(uniq, size=len(uniq), replace=True)])
        m = binary_metrics(y[pick], scores[pick], threshold)
        for k in ("auc", "p_e", "fpr", "tpr"):
            if m[k] is not None:
                vals[k].append(m[k])
    return {k: [round(float(np.percentile(v, 2.5)), 5), round(float(np.percentile(v, 97.5)), 5)]
            for k, v in vals.items()}


# --- training -------------------------------------------------------------------------------

def fit_group(X, y, C):
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000)
    clf.fit((X - mean) / scale, y)
    return mean, scale, clf.coef_[0].copy(), float(clf.intercept_[0])


def build_model(X, y, q, keep, mode, C):
    Xk = X[:, keep]
    if mode == "global":
        return {"all": fit_group(Xk, y, C)}
    return {str(qf): fit_group(Xk[q == qf], y[q == qf], C) for qf in QUALITIES}


def score_with(params, mode, X, q, keep):
    Xk = X[:, keep]
    out = np.empty(len(X))
    for i in range(len(X)):
        g = "all" if mode == "global" else str(min(QUALITIES, key=lambda v: abs(v - q[i])))
        mean, scale, coef, b = params[g]
        z = ((Xk[i] - mean) / scale) @ coef + b
        out[i] = 1 / (1 + np.exp(-np.clip(z, -60, 60)))
    return out


def subset_table(rows, scores, threshold, key):
    """Metrics per value of `key` among stego rows, each against all covers of the split."""
    covers = [i for i, r in enumerate(rows) if r["label"] == 0]
    out = {}
    for value in sorted({key(r) for r in rows if r["label"] == 1}):
        idx = covers + [i for i, r in enumerate(rows) if r["label"] == 1 and key(r) == value]
        out[str(value)] = binary_metrics([rows[i]["label"] for i in idx], scores[idx], threshold)
    return out


def quality_table(rows, scores, threshold):
    out = {}
    for qf in QUALITIES:
        idx = [i for i, r in enumerate(rows) if r["quality"] == qf]
        out[str(qf)] = binary_metrics([rows[i]["label"] for i in idx], scores[idx], threshold)
    return out


def method_quality_table(rows, scores, threshold):
    out = {}
    for m in METHODS:
        for qf in QUALITIES:
            idx = [i for i, r in enumerate(rows) if r["quality"] == qf and r["method"] in ("cover", m)]
            out[f"{m} QF{qf}"] = binary_metrics([rows[i]["label"] for i in idx], scores[idx], threshold)
    return out


def category_table(rows, scores, threshold):
    out = {}
    for cat in sorted({r["category"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["category"] == cat]
        out[cat] = binary_metrics([rows[i]["label"] for i in idx], scores[idx], threshold)
    return out


def pct(v, d=1):
    return "—" if v is None else f"{100 * v:.{d}f}%"


def render_markdown(rep):
    t = rep["test"]
    o = t["overall"]
    ci = t["overall_ci95"]
    lines = [
        "# DCTR JPEG detector on NINJA (display-only)", "",
        f"Run {rep['run_utc']} by `tools/train_jpeg_dctr.py`. Model `{rep['model']['file']}` sha256 "
        f"`{rep['model']['sha256'][:12]}…`. Display-only: never fused and never part of the verdict.", "",
        "## Data and splits", "",
        f"NINJA: {rep['data']['sources']} source images in {len(rep['data']['categories'])} categories, "
        f"qualities {rep['data']['qualities']}, methods {', '.join(METHODS)}; {rep['data']['images']} JPEGs. "
        f"Near-duplicate source pairs confirmed: {rep['data']['near_duplicate_pairs_confirmed']} "
        f"(merged into one group each). Payload size: not stated by the dataset.", "",
        "| Split | Source groups | Covers | Stego |", "|---|---|---|---|"]
    for s in ("train", "val", "test"):
        d = rep["splits"][s]
        lines.append(f"| {s} | {d['groups']} | {d['covers']} | {d['stego']} |")
    sel = rep["selection"]
    lines += ["", "## Model choice (validation only)", "",
              f"Chosen: **{sel['mode']}**, C = {sel['C']}, val AUC {sel['val_auc']:.4f}. "
              f"Threshold {rep['threshold']['value']:.4f} (minimum val P_E {rep['threshold']['val_p_e']:.4f}), "
              "frozen before the test run.", "",
              "| Mode | C | val AUC |", "|---|---|---|"]
    lines += [f"| {c['mode']} | {c['C']} | {c['val_auc']:.4f} |" for c in sel["candidates"]]
    lines += ["", "## Test (held out, frozen model and threshold)", "",
              f"Covers {o['n_cover']}, stego {o['n_stego']} (all three methods). Majority-class baseline "
              f"accuracy {pct(o['majority_baseline_accuracy'])}.", "",
              "| Metric | Value | 95% CI (cluster bootstrap) |", "|---|---|---|",
              f"| ROC-AUC | {o['auc']:.4f} | {ci.get('auc')} |",
              f"| P_E | {o['p_e']:.4f} | {ci.get('p_e')} |",
              f"| FPR (covers flagged) | {pct(o['fpr'])} | {ci.get('fpr')} |",
              f"| TPR (stego flagged) | {pct(o['tpr'])} | {ci.get('tpr')} |",
              f"| Precision | {pct(o['precision'])} | |",
              f"| F1 | {o['f1']:.3f} | |",
              f"| Accuracy | {pct(o['accuracy'])} | |",
              f"| Balanced accuracy | {pct(o['balanced_accuracy'])} | |",
              f"| Confusion (TP / FP / TN / FN) | {o['tp']} / {o['fp']} / {o['tn']} / {o['fn']} | |", "",
              "### Per embedding method (all test covers vs that method)", "",
              "| Method | AUC | P_E | FPR | TPR |", "|---|---|---|---|---|"]
    for k, m in t["per_method"].items():
        lines.append(f"| {k} | {m['auc']:.4f} | {m['p_e']:.4f} | {pct(m['fpr'])} | {pct(m['tpr'])} |")
    lines += ["", "### Per quality (all methods)", "", "| Quality | AUC | P_E | FPR | TPR |", "|---|---|---|---|---|"]
    for k, m in t["per_quality"].items():
        lines.append(f"| QF{k} | {m['auc']:.4f} | {m['p_e']:.4f} | {pct(m['fpr'])} | {pct(m['tpr'])} |")
    lines += ["", "### Per method x quality", "", "| Setting | covers / stego | AUC | P_E | FPR | TPR |",
              "|---|---|---|---|---|---|"]
    for k, m in t["per_method_quality"].items():
        lines.append(f"| {k} | {m['n_cover']} / {m['n_stego']} | {m['auc']:.4f} | {m['p_e']:.4f} | "
                     f"{pct(m['fpr'])} | {pct(m['tpr'])} |")
    lines += ["", "### Per source category (all methods and qualities)", "",
              "| Category | covers / stego | AUC | P_E | FPR | TPR |", "|---|---|---|---|---|---|"]
    for k, m in t["per_category"].items():
        lines.append(f"| {k} | {m['n_cover']} / {m['n_stego']} | {m['auc']:.4f} | {m['p_e']:.4f} | "
                     f"{pct(m['fpr'])} | {pct(m['tpr'])} |")
    lat = rep["feature_seconds"]
    lines += ["", "## Feature extraction time", "",
              f"Per JPEG (decode + DCTR on at most {MAX_SIDE} x {MAX_SIDE} px, one process): median "
              f"{lat['median']:.2f} s, p95 {lat['p95']:.2f} s, max {lat['max']:.2f} s.", "",
              "## Limitations", ""]
    lines += [f"- {x}" for x in rep["limitations"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ninja", default=str(PROJECT_ROOT / "jpeg dataset" / "NINJA"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "jpeg_dctr"))
    ap.add_argument("--model_out", default=str(PROJECT_ROOT / "models" / "jpeg_dctr.npz"))
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    ninja, out = Path(args.ninja), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    items = inventory(ninja)
    groups, pairs = near_duplicate_groups(ninja, items)
    split_of_group = make_splits(groups)
    for r in items:
        r["group"] = groups[r["source"]]
        r["split"] = split_of_group[r["group"]]
    print(f"{len(items)} JPEGs, {len(groups)} sources, {len(set(groups.values()))} groups, "
          f"{sum(p['confirmed'] for p in pairs)} confirmed near-duplicate pairs", flush=True)

    X, q, seconds, shas = extract_all(ninja, items, out / "features.npz", args.workers)
    if not np.array_equal(q, np.array([r["quality"] for r in items])):
        raise SystemExit("estimated JPEG quality differs from the folder name for some files")
    y = np.array([r["label"] for r in items])
    split = np.array([r["split"] for r in items])
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    keep = np.flatnonzero(X[tr].std(axis=0) > 0)

    # Model choice on validation only.
    candidates = []
    for mode in ("global", "per_qf"):
        for C in C_GRID:
            params = build_model(X[tr], y[tr], q[tr], keep, mode, C)
            auc = float(roc_auc_score(y[va], score_with(params, mode, X[va], q[va], keep)))
            candidates.append({"mode": mode, "C": C, "val_auc": round(auc, 6), "params": params})
            print(f"  {mode:7s} C={C:<7g} val AUC {auc:.4f}", flush=True)
    best = max(candidates, key=lambda c: (c["val_auc"], c["mode"] == "global", -c["C"]))
    mode, C, params = best["mode"], best["C"], best["params"]
    val_scores = score_with(params, mode, X[va], q[va], keep)
    threshold, val_pe = min_pe_threshold(y[va], val_scores)

    # Freeze, save, then score the test split once.
    meta = {
        "mode": mode, "C": C, "threshold": threshold, "qualities": list(QUALITIES),
        "feature": {"name": "DCTR", "T": dctr.T, "dim": dctr.FEATURE_DIM, "max_side": MAX_SIDE,
                    "quant_step": "8 * (2 - QF / 50)", "luma": "decoded YCbCr luma (no colour conversion)"},
        "classifier": "L2 logistic regression, class_weight balanced, standardised on train",
        "dataset": "NINJA (jpeg dataset/NINJA, local; origin and licence not recorded)",
        "embedding_methods": list(METHODS),
        "selection": "mode and C by validation ROC-AUC; threshold = minimum validation P_E",
        "trained_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "training_files_sha256": hashlib.sha256("".join(np.array(shas)[tr]).encode()).hexdigest(),
        "seed": SEED,
    }
    model_path = Path(args.model_out)
    det.save_model(model_path, meta, keep, params)
    model = det.load_model(model_path)  # score through the service code path
    test_rows = [r for r, m in zip(items, te) if m]
    test_scores = np.array([model.score_features(X[i], int(q[i])) for i in np.flatnonzero(te)])
    check = score_with(params, mode, X[te], q[te], keep)
    if np.max(np.abs(check - test_scores)) > 1e-4:
        raise SystemExit("saved model does not reproduce the in-memory scores")
    yt = y[te]
    overall = binary_metrics(yt, test_scores, threshold)
    test = {
        "overall": overall,
        "overall_ci95": cluster_bootstrap(yt, test_scores, [r["group"] for r in test_rows], threshold),
        "per_method": subset_table(test_rows, test_scores, threshold, key=lambda r: r["method"]),
        "per_quality": quality_table(test_rows, test_scores, threshold),
        "per_method_quality": method_quality_table(test_rows, test_scores, threshold),
        "per_category": category_table(test_rows, test_scores, threshold),
    }
    val = {"overall": binary_metrics(y[va], val_scores, threshold)}

    # Record a compact test summary inside the model for the API response.
    meta["test_summary"] = {"auc": overall["auc"], "p_e": overall["p_e"], "fpr": overall["fpr"],
                            "tpr": overall["tpr"], "n_cover": overall["n_cover"], "n_stego": overall["n_stego"],
                            "per_method_auc": {k: v["auc"] for k, v in test["per_method"].items()},
                            "scope": "NINJA test split, source-grouped; not a guarantee on other JPEGs"}
    det.save_model(model_path, meta, keep, params)
    model = det.load_model(model_path)

    splits = {s: {"groups": len({r["group"] for r in items if r["split"] == s}),
                  "covers": sum(1 for r in items if r["split"] == s and r["label"] == 0),
                  "stego": sum(1 for r in items if r["split"] == s and r["label"] == 1)} for s in ("train", "val", "test")}
    rep = {
        "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": {"file": model_path.relative_to(PROJECT_ROOT).as_posix() if model_path.is_relative_to(PROJECT_ROOT) else model_path.name,
                  "sha256": model.sha256, "mode": mode, "C": C, "features_used": int(len(keep))},
        "data": {"sources": len(groups), "groups": len(set(groups.values())), "images": len(items),
                 "categories": sorted({r["category"] for r in items}), "qualities": list(QUALITIES),
                 "near_duplicate_pairs_confirmed": sum(p["confirmed"] for p in pairs),
                 "near_duplicate_candidates": pairs},
        "splits": splits,
        "selection": {"mode": mode, "C": C, "val_auc": best["val_auc"],
                      "candidates": [{k: v for k, v in c.items() if k != "params"} for c in candidates]},
        "threshold": {"value": threshold, "val_p_e": val_pe, "rule": "minimum validation P_E"},
        "val": val,
        "test": test,
        "feature_seconds": {"median": float(np.median(seconds)), "p95": float(np.percentile(seconds, 95)),
                            "max": float(seconds.max())},
        "limitations": [
            "299 source images; intervals are wide and the result is specific to NINJA's sources and settings.",
            "Payload size is not stated by the dataset (measured luma change rates: 7-11% of non-zero coefficients).",
            "Trained on qualities 70 / 80 / 90 with standard IJG tables only; other qualities are unvalidated.",
            "Large images are scored on a centred 1024 x 1024 grid-aligned crop.",
            "DCTR implementation checked by its defining properties, not against the authors' reference code.",
            "Display-only: never fused and never changes the verdict; JPEG verdicts stay UNCERTAIN.",
        ],
        "seconds_total": round(time.time() - t_start, 1),
    }
    (out / "summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(render_markdown(rep), encoding="utf-8")
    (out / "splits.json").write_text(json.dumps({r["source"]: {"group": r["group"], "split": r["split"]}
                                                 for r in items}, indent=2, sort_keys=True), encoding="utf-8")
    with open(out / "test_scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "label", "method", "quality", "category", "group", "score", "flagged"])
        for r, s in zip(test_rows, test_scores):
            w.writerow([r["rel_path"], r["label"], r["method"], r["quality"], r["category"], r["group"],
                        round(float(s), 6), int(s >= threshold)])
    print(f"chosen {mode} C={C}; threshold {threshold:.4f}; test AUC {overall['auc']}, P_E {overall['p_e']}, "
          f"FPR {overall['fpr']}, TPR {overall['tpr']}")
    print(f"wrote {out / 'summary.md'} and {model_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
