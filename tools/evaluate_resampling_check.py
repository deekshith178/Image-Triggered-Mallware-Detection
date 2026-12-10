"""
Evaluate the upscaling check (app/ensemble/resampling.py) and choose its threshold on
validation data only.

Steps (one run):
  1. val: score every manifest image (the genuine false-flag population) and upscaled /
     resampled copies of a seeded sample per class (made in memory from the RGB decode, the
     same convention as app/robustness/transforms.py). Choose the threshold on val alone:
     the smallest grid value (step 0.01) above every val genuine score.
  2. test (optional): the same scores with that threshold frozen.
  3. robustness copies (optional): regenerate a transform's copies from the originals kept in
     <robustness_dir>/copies/original/, check them against the sha256 recorded in
     transformed_manifest.csv, score them, and recompute the final verdict with the
     configured decision policy using the run's recorded SRNet scores and freshly computed
     classical votes / payload evidence, once without and once with the check.
  4. upscaled-copy components (optional): the same verdict comparison for copies written by
     --export_copies and scored by tools/extract_decision_components.py.

Pixel arrays only: clean files are RGBA with metadata and stego files RGB, so any file-level
feature would separate the classes for the wrong reason.

  .venv/Scripts/python tools/evaluate_resampling_check.py \
      --val_manifest data/processed/manifest_val.csv \
      --test_manifest data/processed/manifest_test.csv \
      --robustness_dir reports/robustness/srnet_run2_test_200 \
      --components_dir <dir written by --export_copies> --out reports/resampling_check

  # write upscaled copies of a seeded val clean sample for SRNet / classical extraction:
  .venv/Scripts/python tools/evaluate_resampling_check.py --export_copies <dir> --export_n 200
"""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ensemble.resampling import (LINEAR_X2, NEAREST_DUPLICATION,  # noqa: E402
                                     resampling_evidence)
from app.evaluation.dataset import resolve_image_path  # noqa: E402

R = Image.Resampling
# name -> (scale, resample, kind). "upscale" copies are the ones the check should flag;
# "downscale" copies are resampled but not upscaled (reported, not targeted).
VARIANTS = {
    "nearest_x2": (2.0, R.NEAREST, "upscale"),
    "nearest_x3": (3.0, R.NEAREST, "upscale"),
    "nearest_x1p5": (1.5, R.NEAREST, "upscale"),
    "nearest_x1p25": (1.25, R.NEAREST, "upscale"),
    "bilinear_x2": (2.0, R.BILINEAR, "upscale"),
    "bilinear_x1p5": (1.5, R.BILINEAR, "upscale"),
    "bicubic_x2": (2.0, R.BICUBIC, "upscale"),
    "lanczos_x2": (2.0, R.LANCZOS, "upscale"),
    "bilinear_x0p5": (0.5, R.BILINEAR, "downscale"),
    "lanczos_x0p9": (0.9, R.LANCZOS, "downscale"),
}
EXPORT_VARIANTS = ("nearest_x2", "bilinear_x2", "bicubic_x2", "nearest_x1p5", "bilinear_x1p5")
GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)
SEED = 42
SCORE_COLUMNS = ["rel_path", "label", "algorithm", "cover_id", "variant", "height", "width",
                 "score", "pattern", "dup_rows", "dup_cols", "lin_rows", "lin_cols", "seconds"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wilson(k: int, n: int, z: float = 1.959964):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def resized(rgb: Image.Image, variant: str) -> Image.Image:
    scale, resample, _ = VARIANTS[variant]
    w, h = rgb.size
    return rgb.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), resample)


def score_row(a: np.ndarray, base: dict, variant: str, t0: float) -> dict:
    ev = resampling_evidence(a)
    p = ev["patterns"]
    return {**base, "variant": variant, "height": a.shape[0], "width": a.shape[1],
            "score": ev["score"], "pattern": ev["pattern"] or "",
            "dup_rows": p[NEAREST_DUPLICATION]["rows"]["score"],
            "dup_cols": p[NEAREST_DUPLICATION]["columns"]["score"],
            "lin_rows": p[LINEAR_X2]["rows"]["score"], "lin_cols": p[LINEAR_X2]["columns"]["score"],
            "seconds": round(time.perf_counter() - t0, 4)}


def score_job(job):
    rel, label, algorithm, cover_id, variants = job
    with Image.open(resolve_image_path(rel)) as img:
        rgb = img.convert("RGB")
    base = {"rel_path": rel, "label": int(label), "algorithm": algorithm, "cover_id": cover_id}
    rows = []
    for v in variants:
        t0 = time.perf_counter()
        im = rgb if v == "original" else resized(rgb, v)
        rows.append(score_row(np.asarray(im, dtype=np.uint8), base, v, t0))
    return rows


def read_manifest(path) -> list:
    path = Path(path)
    path = path if path.is_absolute() else PROJECT_ROOT / path
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def seeded_sample(rows, n_per_class: int) -> set:
    chosen = set()
    for label in sorted({r["label"] for r in rows}):
        group = sorted((r["rel_path"] for r in rows if r["label"] == label))
        random.Random(SEED).shuffle(group)
        chosen.update(group[:n_per_class])
    return chosen


def score_split(rows, n_variant: int, workers: int, out_csv: Path) -> list:
    sample = seeded_sample(rows, n_variant)
    jobs = [(r["rel_path"], r["label"], r["algorithm"], r.get("cover_id", ""),
             ["original"] + (list(VARIANTS) if r["rel_path"] in sample else [])) for r in rows]
    out = []
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(score_job, jobs, chunksize=16), 1):
            out.extend(res)
            if i % 1000 == 0 or i == len(jobs):
                print(f"  {out_csv.name}: {i}/{len(jobs)} images, {time.time() - t0:.0f} s", flush=True)
    write_csv(out_csv, out, SCORE_COLUMNS)
    return out


def write_csv(path: Path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def choose_threshold(val_rows) -> dict:
    genuine = np.array([r["score"] for r in val_rows if r["variant"] == "original"])
    above = GRID[GRID > genuine.max()]
    if above.size == 0:
        raise SystemExit("no grid threshold is above every val genuine score; check not usable")
    t = float(above[0])
    covers = {r["cover_id"] for r in val_rows if r["variant"] == "original"}
    return {"threshold": t, "rule": "smallest grid value (step 0.01) above every val genuine score",
            "val_genuine_n": int(genuine.size), "val_covers": len(covers),
            "val_genuine_max": float(genuine.max()),
            "val_genuine_quantiles": {q: float(np.quantile(genuine, float(q)))
                                      for q in ("0.5", "0.9", "0.99", "0.999")},
            "conformal_note": (f"For exchangeable images, a new genuine image exceeds the maximum "
                               f"of n val scores with probability <= 1/(n+1): "
                               f"{1 / (genuine.size + 1):.5f} over images, "
                               f"{1 / (len(covers) + 1):.5f} over the {len(covers)} cover groups "
                               "(the clean and stego versions of one cover are not independent).")}


def flag_table(rows, threshold: float) -> dict:
    """variant -> label -> {n, flagged, rate, ci95, score quantiles, pattern counts}."""
    table = {}
    for v in ["original"] + list(VARIANTS):
        for label in (0, 1):
            s = [r for r in rows if r["variant"] == v and int(r["label"]) == label]
            if not s:
                continue
            scores = np.array([r["score"] for r in s])
            k = int((scores >= threshold).sum())
            lo, hi = wilson(k, len(s))
            pats = {}
            for r in s:
                if r["score"] >= threshold:
                    pats[r["pattern"]] = pats.get(r["pattern"], 0) + 1
            table.setdefault(v, {})["clean" if label == 0 else "stego"] = {
                "n": len(s), "flagged": k, "rate": k / len(s), "ci95": [lo, hi],
                "score_min": float(scores.min()), "score_median": float(np.median(scores)),
                "score_max": float(scores.max()), "flagged_by_pattern": pats,
                "median_seconds": float(np.median([r["seconds"] for r in s]))}
    return table


# --- verdict effect ---------------------------------------------------------------------------

def load_policy(threshold: float):
    """The configured policy with the upscaling threshold chosen in this run."""
    from app.ensemble import decision_policy as dp
    policy, problem = dp.load_policy(dp.policy_path(str(PROJECT_ROOT)))
    if problem:
        raise SystemExit(problem)
    return dp.with_overrides(policy, resampling_threshold=threshold, abstain_on_resampled_input=True)


def verdicts(policy, spatial, vote, evidence, resampling, height, width, sha):
    from app.ensemble import decision_policy as dp
    from app.ensemble.fusion import FUSION_WEIGHTS, fuse_scores
    fused = fuse_scores({"classical": vote, "spatial_dl": spatial, "jpeg_dl": None},
                        FUSION_WEIGHTS, {"jpeg_dl": "not a JPEG input"})
    inputs = dict(confidence=fused["confidence"],
                  branch_scores={"classical": vote, "spatial_dl": spatial, "jpeg_dl": None},
                  payload={"applicable": True, "evidence": evidence, "error": None},
                  is_jpeg=False, image_size={"height": height, "width": width},
                  spatial_model_sha256=sha)
    before = dp.decide(policy, **inputs)
    after = dp.decide(policy, resampling=resampling, **inputs)
    return fused["confidence"], before, after


def verdict_summary(records) -> dict:
    out = {}
    for label in (0, 1):
        s = [r for r in records if int(r["label"]) == label]
        if not s:
            continue
        key = "clean" if label == 0 else "stego"
        out[key] = {"n": len(s)}
        for when in ("before", "after"):
            counts = {}
            for r in s:
                counts[r[f"verdict_{when}"]] = counts.get(r[f"verdict_{when}"], 0) + 1
            out[key][when] = counts
        trans = {}
        for r in s:
            t = f"{r['verdict_before']} -> {r['verdict_after']}"
            trans[t] = trans.get(t, 0) + 1
        out[key]["transitions"] = trans
    return out


def classical_job(job):
    path, rel = job
    sys.path.insert(0, str(PROJECT_ROOT / "tools"))
    from extract_decision_components import extract_row
    with Image.open(path) as img:
        rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    t0 = time.perf_counter()
    row = extract_row(rgb, ["classical", "payload"], "")
    row["resampling"] = resampling_evidence(rgb)
    row["check_seconds"] = round(time.perf_counter() - t0, 4)
    row.update(rel=rel, height=rgb.shape[0], width=rgb.shape[1])
    return row


def robustness_copies(rob_dir: Path, transform_name: str, threshold: float, workers: int,
                      policy) -> tuple[dict, list]:
    from app.robustness.transforms import TRANSFORMS, apply_transform
    transform = TRANSFORMS[transform_name]
    man = [r for r in read_manifest(rob_dir / "transformed_manifest.csv")
           if r["transform"] == transform_name]
    per_image = {(r["rel_path"], r["transform"]): r for r in read_manifest(rob_dir / "per_image.csv")}
    results = json.loads((rob_dir / "robustness_results.json").read_text(encoding="utf-8"))
    sha = results["models"]["srnet"]["sha256"] if "srnet" in results.get("models", {}) else None
    with tempfile.TemporaryDirectory() as tmp:
        jobs, mismatched = [], 0
        for r in man:
            src = rob_dir / "copies" / "original" / str(int(r["cover_id"])) / Path(r["rel_path"]).name
            dst = apply_transform(transform, src, Path(tmp) / str(int(r["cover_id"])))
            if sha256_file(dst) != r["out_sha256"]:
                mismatched += 1
            jobs.append((str(dst), r["rel_path"]))
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(classical_job, jobs, chunksize=8))
    records = []
    for r, m in zip(rows, man):
        pi = per_image[(m["rel_path"], transform_name)]
        spatial = float(pi["srnet_score"])
        conf, before, after = verdicts(policy, spatial, r["classical_vote"], r["payload_evidence"],
                                       r["resampling"], r["height"], r["width"], sha)
        records.append({"rel_path": m["rel_path"], "label": int(m["label"]),
                        "algorithm": m["algorithm"], "payload_status": m["payload_status"],
                        "height": r["height"], "width": r["width"],
                        "resampling_score": r["resampling"]["score"],
                        "pattern": r["resampling"]["pattern"] or "",
                        "srnet_score": spatial, "classical_vote": r["classical_vote"],
                        "payload_evidence": r["payload_evidence"], "confidence": conf,
                        "verdict_before": before["verdict"], "verdict_after": after["verdict"]})
    flagged = [x for x in records if x["resampling_score"] >= threshold]
    clean = [x for x in records if x["label"] == 0]
    srnet_fa = [x for x in clean if x["srnet_score"] >= 0.81]
    summary = {
        "transform": transform_name, "copies": len(records),
        "regenerated_sha256_mismatches": mismatched,
        "srnet_checkpoint_sha256": sha, "policy": policy.name,
        "flagged": {"clean": sum(1 for x in flagged if x["label"] == 0), "clean_n": len(clean),
                    "stego": sum(1 for x in flagged if x["label"] == 1),
                    "stego_n": len(records) - len(clean)},
        "srnet_clean_false_alarms_at_0p81": len(srnet_fa),
        "srnet_clean_false_alarms_flagged_by_check": sum(1 for x in srnet_fa
                                                         if x["resampling_score"] >= threshold),
        "verdicts": verdict_summary(records),
    }
    return summary, records


def components_effect(comp_dir: Path, threshold: float, policy) -> tuple[dict, list]:
    man = {r["rel_path"]: r for r in read_manifest(comp_dir / "manifest_upscaled.csv")}
    spatial = {r["rel_path"]: r for r in read_manifest(comp_dir / "components_spatial.csv")}
    classical = {r["rel_path"]: r for r in read_manifest(comp_dir / "components_classical.csv")}
    meta = json.loads((comp_dir / "components_spatial.meta.json").read_text(encoding="utf-8"))
    sha = meta.get("spatial_model_sha256")
    records = []
    for rel, m in man.items():
        if rel not in spatial or rel not in classical or spatial[rel]["spatial_error"]:
            continue
        with Image.open(rel) as img:
            rgb = np.array(img.convert("RGB"), dtype=np.uint8)
        ev = resampling_evidence(rgb)
        s, c = spatial[rel], classical[rel]
        conf, before, after = verdicts(policy, float(s["spatial_score"]), float(c["classical_vote"]),
                                       float(c["payload_evidence"]), ev, rgb.shape[0], rgb.shape[1], sha)
        records.append({"variant": m["variant"], "source_rel_path": m["source_rel_path"],
                        "label": int(m["label"]), "resampling_score": ev["score"],
                        "pattern": ev["pattern"] or "", "srnet_score": float(s["spatial_score"]),
                        "srnet_tiles": s["spatial_tiles"], "classical_vote": float(c["classical_vote"]),
                        "payload_evidence": float(c["payload_evidence"]), "confidence": conf,
                        "verdict_before": before["verdict"], "verdict_after": after["verdict"]})
    by_variant = {}
    for v in sorted({r["variant"] for r in records}):
        s = [r for r in records if r["variant"] == v]
        by_variant[v] = {"n": len(s),
                         "flagged": sum(1 for r in s if r["resampling_score"] >= threshold),
                         "srnet_ge_0p81": sum(1 for r in s if r["srnet_score"] >= 0.81),
                         "verdicts": verdict_summary(s)}
    return {"components_dir_meta": {"spatial_model_sha256": sha, "policy": policy.name},
            "by_variant": by_variant}, records


def export_copies(out_dir: Path, n: int, manifest: str):
    rows = [r for r in read_manifest(manifest) if r["label"] == "0"]  # manifest order
    random.Random(SEED).shuffle(rows)
    rows = sorted(rows[:n], key=lambda r: r["rel_path"])
    man = []
    for r in rows:
        with Image.open(resolve_image_path(r["rel_path"])) as img:
            rgb = img.convert("RGB")
        for v in EXPORT_VARIANTS:
            d = out_dir / v
            d.mkdir(parents=True, exist_ok=True)
            p = d / Path(r["rel_path"]).name
            resized(rgb, v).save(p, format="PNG", compress_level=6)
            man.append({**r, "rel_path": str(p), "variant": v, "source_rel_path": r["rel_path"]})
    write_csv(out_dir / "manifest_upscaled.csv", man, list(man[0]))
    print(f"wrote {len(man)} copies of {len(rows)} covers to {out_dir}")


def fmt_rate(d):
    lo, hi = d["ci95"]
    return f"{d['flagged']}/{d['n']} ({100 * d['rate']:.2f}%; 95% CI {100 * lo:.2f}–{100 * hi:.2f}%)"


def write_summary(path: Path, res: dict):
    sel = res["selection"]
    t = sel["threshold"]
    L = ["# Upscaling check: validation choice and held-out results", "",
         f"Generated {res['generated_utc']} by `tools/evaluate_resampling_check.py`. Check: "
         "`app/ensemble/resampling.py` (pixel arrays only).", "",
         "## Threshold (val only)", "",
         f"- Rule: {sel['rule']}.",
         f"- Val genuine images: {sel['val_genuine_n']} ({sel['val_covers']} covers); max score "
         f"{sel['val_genuine_max']:.4f}; quantiles " + ", ".join(
             f"p{float(q) * 100:g} {v:.4f}" for q, v in sel["val_genuine_quantiles"].items()) + ".",
         f"- **Threshold {t}**. {sel['conformal_note']}", ""]
    for split in ("val", "test"):
        if split not in res["flags"]:
            continue
        L += [f"## {split}: flag rate at {t}", "",
              "Genuine = the unmodified manifest images (false flags). Copies are made from the "
              "RGB decode of a seeded sample per class.", "",
              "| input | kind | clean flagged | stego flagged | median score (clean) | ms/img |",
              "|---|---|---|---|---|---|"]
        for v, d in res["flags"][split].items():
            kind = "genuine" if v == "original" else VARIANTS[v][2]
            c, s = d.get("clean"), d.get("stego")
            L.append(f"| `{v}` | {kind} | {fmt_rate(c) if c else '–'} | {fmt_rate(s) if s else '–'} | "
                     f"{c['score_median']:.3f} | {1000 * c['median_seconds']:.0f} |")
        L.append("")
    if "robustness" in res:
        r = res["robustness"]
        L += [f"## Robustness copies `{r['transform']}` (regenerated)", "",
              f"- {r['copies']} copies regenerated from the kept originals; sha256 mismatches vs "
              f"the recorded copies: {r['regenerated_sha256_mismatches']}.",
              f"- Flagged: clean {r['flagged']['clean']}/{r['flagged']['clean_n']}, stego "
              f"{r['flagged']['stego']}/{r['flagged']['stego_n']}.",
              f"- SRNet clean false alarms at 0.81 (recorded scores): "
              f"{r['srnet_clean_false_alarms_at_0p81']}; flagged by the check: "
              f"{r['srnet_clean_false_alarms_flagged_by_check']}.",
              f"- Final verdict with policy `{r['policy']}` (recorded SRNet score + recomputed "
              "classical vote and payload evidence), without -> with the check:"]
        for k, v in r["verdicts"].items():
            L.append(f"  - {k} (n = {v['n']}): " + ", ".join(f"{t_}: {n}" for t_, n in sorted(v["transitions"].items())))
        L.append("")
    if "components" in res:
        L += ["## Upscaled val clean copies with SRNet + classical scores", "",
              "| copy | n | flagged | SRNet ≥ 0.81 | verdicts without the check | with the check |",
              "|---|---|---|---|---|---|"]
        for v, d in res["components"]["by_variant"].items():
            vv = d["verdicts"].get("clean", {})
            L.append(f"| `{v}` | {d['n']} | {d['flagged']} | {d['srnet_ge_0p81']} | "
                     f"{vv.get('before')} | {vv.get('after')} |")
        L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--val_manifest", default="data/processed/manifest_val.csv")
    ap.add_argument("--test_manifest", default=None)
    ap.add_argument("--variant_n", type=int, default=500, help="copies per class per split")
    ap.add_argument("--robustness_dir", default=None)
    ap.add_argument("--robustness_transform", default="resize_nearest_x2")
    ap.add_argument("--components_dir", default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="reports/resampling_check")
    ap.add_argument("--export_copies", default=None, help="write upscaled val clean copies and exit")
    ap.add_argument("--export_n", type=int, default=200)
    args = ap.parse_args(argv)

    if args.export_copies:
        export_copies(Path(args.export_copies), args.export_n, args.val_manifest)
        return
    out = Path(args.out)
    out = out if out.is_absolute() else PROJECT_ROOT / out
    res = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "argv": sys.argv[1:], "variants": {k: {"scale": v[0], "resample": v[1].name, "kind": v[2]}
                                             for k, v in VARIANTS.items()},
           "variant_sample": {"per_class": args.variant_n, "seed": SEED}, "flags": {}}

    val = score_split(read_manifest(args.val_manifest), args.variant_n, args.workers,
                      out / "scores_val.csv")
    res["selection"] = choose_threshold(val)
    t = res["selection"]["threshold"]
    print(f"threshold chosen on val: {t}", flush=True)
    res["flags"]["val"] = flag_table(val, t)
    if args.test_manifest:
        test = score_split(read_manifest(args.test_manifest), args.variant_n, args.workers,
                           out / "scores_test.csv")
        res["flags"]["test"] = flag_table(test, t)
    policy = load_policy(t) if (args.robustness_dir or args.components_dir) else None
    if args.robustness_dir:
        rob = Path(args.robustness_dir)
        rob = rob if rob.is_absolute() else PROJECT_ROOT / rob
        res["robustness"], recs = robustness_copies(rob, args.robustness_transform, t,
                                                    args.workers, policy)
        res["robustness"]["robustness_dir"] = rob.relative_to(PROJECT_ROOT).as_posix()
        write_csv(out / f"robustness_{args.robustness_transform}.csv", recs, list(recs[0]))
    if args.components_dir:
        res["components"], recs = components_effect(Path(args.components_dir), t, policy)
        write_csv(out / "upscaled_val_clean_verdicts.csv", recs, list(recs[0]))
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_summary(out / "summary.md", res)
    print(f"wrote {out / 'summary.md'}")


if __name__ == "__main__":
    main()
