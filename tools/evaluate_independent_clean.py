"""
False alarms of the deployed system on clean images from outside the project's dataset.

Every input image is clean by construction (its provenance, not a detector, says so), so a
STEGO_DETECTED verdict is a false alarm. Nothing is tuned on these images: the shipped
decision policy (models/decision_policy.json) and the run2 SRNet are used as deployed.
Images are never filtered by any model's output.

Two sources:

* ``--ninja_covers DIR``: the NINJA cover JPEGs (DIR/Raw/Cover/QF*/<category>/*.jpg).
  ``--as png`` (default) decodes each JPEG to RGB and analyses the pixel array, which is
  exactly what the service sees for a PNG saved from that photo ("photo saved as PNG"; in
  scope). ``--as jpeg`` analyses the file as a JPEG (out of scope: expected UNCERTAIN).
* ``--folder DIR``: any PNG / JPEG files below DIR (e.g. data/raw/independent_clean). PNGs
  are analysed as PNG, JPEGs as JPEG.

Reports the false-alarm rate (Wilson 95% interval, and a cluster bootstrap over source
images when several versions of one source are present), the abstention rate with reasons,
which rule produced each STEGO verdict, and results per category, per JPEG quality and
per image-size band. No image content is written: only paths, hashes and scores.

  .venv/Scripts/python tools/evaluate_independent_clean.py --ninja_covers "jpeg dataset/NINJA" \
      --workers 6 --out reports/independent_clean/ninja_covers_png
"""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

IMAGE_EXT = {".png", ".jpg", ".jpeg"}
SEED = 42
BOOTSTRAPS = 1000

_DETECTOR = None


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 5), round(min(1.0, c + h), 5)]


def ninja_items(root: Path):
    items = []
    for p in sorted((root / "Raw" / "Cover").glob("QF*/*/*.jpg")):
        qf, cat = p.parent.parent.name, p.parent.name
        items.append({"path": str(p), "rel_path": p.relative_to(root).as_posix(), "category": cat,
                      "quality": int(qf.replace("QF", "")), "source": f"{cat}/{p.stem}"})
    return items


def folder_items(root: Path):
    items = []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXT:
            rel = p.relative_to(root)
            items.append({"path": str(p), "rel_path": rel.as_posix(),
                          "category": rel.parts[0] if len(rel.parts) > 1 else "(top level)",
                          "quality": None, "source": rel.as_posix()})
    return items


def _init_worker(threads: int, explain_dir: str):
    import torch
    torch.set_num_threads(threads)
    from app.ensemble import fusion
    fusion.EXPLAIN_DIR = explain_dir
    global _DETECTOR
    from app import config
    _DETECTOR = fusion.EnsembleDetector(spatial_model_path=config.SPATIAL_MODEL_PATH,
                                        jpeg_model_path=config.JPEG_MODEL_PATH)


def _analyse(args):
    path, mode = args
    from PIL import Image
    t0 = time.perf_counter()
    raw = Path(path).read_bytes()
    out = {"sha256": hashlib.sha256(raw).hexdigest(), "error": ""}
    try:
        with Image.open(path) as im:
            fmt = (im.format or "").upper()
            out.update(width=im.size[0], height=im.size[1], format=fmt)
            if mode == "png" or fmt != "JPEG":
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                res = _DETECTOR.analyze(rgb, request_id="clean")
                out["analysed_as"] = "PNG (decoded pixels)" if fmt == "JPEG" else fmt
            else:
                res = _DETECTOR.analyze(path, request_id="clean")
                out["analysed_as"] = "JPEG"
        d = res.get("decision") or {}
        br = res.get("branch_results") or {}
        checks = d.get("input_checks") or {}
        out.update(
            verdict=res["verdict"], rule=d.get("rule"), band_verdict=d.get("band_verdict"),
            reasons=";".join(d.get("uncertainty_reasons") or []),
            confidence=res.get("confidence"),
            spatial=(br.get("spatial_dl") or {}).get("score"),
            tiles=(br.get("spatial_dl") or {}).get("tiles_scored"),
            classical=(br.get("classical") or {}).get("consensus_verdict"),
            payload_evidence=(br.get("payload_structure") or {}).get("evidence"),
            resampling_flagged=((checks.get("resampling") or {}).get("flagged")),
        )
    except Exception as e:  # recorded; never silently dropped
        out.update(verdict="ERROR", error=f"{type(e).__name__}: {e}")
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def size_band(r):
    mp = (r.get("width") or 0) * (r.get("height") or 0) / 1e6
    return "< 0.5 MP" if mp < 0.5 else "0.5-2 MP" if mp < 2 else "2-8 MP" if mp < 8 else ">= 8 MP"


def rates(rows):
    n = len(rows)
    stego = sum(r["verdict"] == "STEGO_DETECTED" for r in rows)
    unc = sum(r["verdict"] == "UNCERTAIN" for r in rows)
    clean = sum(r["verdict"] == "CLEAN" for r in rows)
    err = sum(r["verdict"] == "ERROR" for r in rows)
    return {"n": n, "stego_detected": stego, "uncertain": unc, "clean": clean, "errors": err,
            "false_alarm_rate": round(stego / n, 5) if n else None, "false_alarm_ci95": wilson(stego, n),
            "abstention_rate": round(unc / n, 5) if n else None,
            "false_alarm_rate_among_decided": round(stego / (stego + clean), 5) if stego + clean else None}


def cluster_ci(rows, seed=SEED, reps=BOOTSTRAPS):
    by = defaultdict(list)
    for r in rows:
        by[r["source"]].append(r["verdict"] == "STEGO_DETECTED")
    keys = sorted(by)
    if len(keys) == len(rows) or len(keys) < 2:
        return None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = rng.integers(0, len(keys), len(keys))
        flags = [f for i in pick for f in by[keys[i]]]
        vals.append(sum(flags) / len(flags))
    return [round(float(np.percentile(vals, 2.5)), 5), round(float(np.percentile(vals, 97.5)), 5)]


def table(rows, key):
    groups = defaultdict(list)
    for r in rows:
        groups[str(key(r))].append(r)
    return {k: rates(v) for k, v in sorted(groups.items())}


def pct(v):
    return "—" if v is None else f"{100 * v:.1f}%"


def ci_text(ci):
    return "—" if not ci else f"{100 * ci[0]:.1f}–{100 * ci[1]:.1f}%"


def render(rep):
    o = rep["overall"]
    lines = [
        f"# Independent clean images: {rep['name']}", "",
        f"Run {rep['run_utc']} by `tools/evaluate_independent_clean.py`. Deployed policy "
        f"`{rep['policy']['name']}` (threshold {rep['policy']['stego_threshold']}), spatial checkpoint "
        f"sha256 `{(rep['spatial_sha256'] or '')[:12]}…`. Inputs: {rep['source_description']}. Every image is "
        "clean by provenance; nothing was filtered or tuned on these images.", "",
        "| | Value |", "|---|---|",
        f"| Images | {o['n']} ({rep['sources']} source images) |",
        f"| **STEGO DETECTED (false alarms)** | **{o['stego_detected']} = {pct(o['false_alarm_rate'])}** "
        f"(Wilson {ci_text(o['false_alarm_ci95'])}"
        + (f"; cluster bootstrap over sources {ci_text(rep['overall_cluster_ci95'])}" if rep["overall_cluster_ci95"] else "")
        + ") |",
        f"| UNCERTAIN | {o['uncertain']} = {pct(o['abstention_rate'])} |",
        f"| NO STEGO DETECTED | {o['clean']} |",
        f"| Errors | {o['errors']} |",
        f"| False alarms among decided images | {pct(o['false_alarm_rate_among_decided'])} |", "",
        "## What produced the false alarms", "",
        "| Rule | STEGO verdicts |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rep["false_alarm_rules"].items()] or ["| — | 0 |"]
    lines += ["", "## UNCERTAIN reasons", "", "| Reason | Images |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rep["uncertain_reasons"].items()] or ["| — | 0 |"]
    for title, key in (("Per category", "per_category"), ("Per JPEG quality of the original", "per_quality"),
                       ("Per image size", "per_size")):
        if not rep[key]:
            continue
        lines += ["", f"## {title}", "", "| Group | n | STEGO (false alarm) | 95% CI | UNCERTAIN | CLEAN |",
                  "|---|---|---|---|---|---|"]
        for k, v in rep[key].items():
            lines.append(f"| {k} | {v['n']} | {v['stego_detected']} ({pct(v['false_alarm_rate'])}) | "
                         f"{ci_text(v['false_alarm_ci95'])} | {v['uncertain']} | {v['clean']} |")
    s = rep["spatial_scores"]
    lines += ["", "## Score distributions (clean images)", "",
              f"- SRNet max-over-tiles score: median {s['median']}, p90 {s['p90']}, p99 {s['p99']}, max {s['max']} "
              f"(the deployed band flags confidence >= {rep['policy']['stego_threshold']}).",
              f"- Fused confidence: median {rep['confidence_scores']['median']}, p90 {rep['confidence_scores']['p90']}, "
              f"max {rep['confidence_scores']['max']}.",
              f"- Analysis time per image: median {rep['seconds']['median']} s, max {rep['seconds']['max']} s "
              f"({rep['workers']} worker processes).", "",
              "Per-image results (hashes, sizes, verdicts and scores only): `per_image.csv`.", ""]
    return "\n".join(lines)


def _quantiles(values):
    v = np.array([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if not v.size:
        return {"median": None, "p90": None, "p99": None, "max": None}
    return {"median": round(float(np.median(v)), 4), "p90": round(float(np.percentile(v, 90)), 4),
            "p99": round(float(np.percentile(v, 99)), 4), "max": round(float(v.max()), 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ninja_covers")
    src.add_argument("--folder")
    ap.add_argument("--as", dest="as_", choices=("png", "jpeg"), default="png",
                    help="NINJA only: analyse decoded pixels as PNG (default) or the JPEG file itself")
    ap.add_argument("--limit", type=int, default=None, help="first N images (smoke runs)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from app import config
    from app.ensemble import decision_policy as dp

    if args.ninja_covers:
        items = ninja_items(Path(args.ninja_covers))
        mode = args.as_
        name = f"NINJA covers analysed as {'PNG (decoded pixels)' if mode == 'png' else 'JPEG'}"
        desc = (f"{len(items)} NINJA cover JPEGs ({len({i['source'] for i in items})} sources x QF 70/80/90), "
                + ("decoded to RGB and analysed as a PNG of the same pixels" if mode == "png" else "analysed as JPEG files"))
    else:
        items = folder_items(Path(args.folder))
        mode = "native"
        name = f"folder {Path(args.folder).name}"
        desc = f"{len(items)} images below {Path(args.folder).name}/ (PNG as PNG, JPEG as JPEG)"
    if args.limit:
        items = items[:args.limit]
    if not items:
        raise SystemExit("no images found")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy, problem = dp.load_policy(dp.policy_path(PROJECT_ROOT))
    if problem:
        raise SystemExit(f"deployed policy problem: {problem}")
    spatial_path = config.SPATIAL_MODEL_PATH
    spatial_sha = dp.file_sha256(spatial_path if os.path.isabs(spatial_path) else str(PROJECT_ROOT / spatial_path))

    t0 = time.time()
    rows = []
    with tempfile.TemporaryDirectory() as explain_dir, ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker, initargs=(args.threads, explain_dir)) as pool:
        for n, (item, res) in enumerate(zip(items, pool.map(_analyse, [(i["path"], mode) for i in items])), 1):
            row = {k: v for k, v in item.items() if k != "path"}
            row.update(res)
            rows.append(row)
            if n % 25 == 0 or n == len(items):
                fa = sum(r["verdict"] == "STEGO_DETECTED" for r in rows)
                print(f"  {n}/{len(items)}  {time.time() - t0:.0f} s  false alarms so far {fa}", flush=True)

    stego_rows = [r for r in rows if r["verdict"] == "STEGO_DETECTED"]
    unc_reasons = Counter(x for r in rows if r["verdict"] == "UNCERTAIN" for x in (r.get("reasons") or "").split(";") if x)
    rep = {
        "name": name, "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_description": desc, "analysis_mode": mode, "sources": len({r["source"] for r in rows}),
        "policy": {"name": policy.name, "stego_threshold": policy.stego_threshold,
                   "clean_threshold": policy.clean_threshold},
        "spatial_sha256": spatial_sha, "workers": args.workers,
        "rule": "pre-set: deployed policy and models unchanged; every image clean by provenance; "
                "STEGO_DETECTED = false alarm; no image filtered by any model",
        "overall": rates(rows), "overall_cluster_ci95": cluster_ci(rows),
        "false_alarm_rules": dict(Counter(r.get("rule") for r in stego_rows)),
        "uncertain_reasons": dict(unc_reasons.most_common()),
        "per_category": table(rows, lambda r: r["category"]),
        "per_quality": table(rows, lambda r: f"QF{r['quality']}") if any(r.get("quality") for r in rows) else {},
        "per_size": table(rows, size_band),
        "spatial_scores": _quantiles([r.get("spatial") for r in rows]),
        "confidence_scores": _quantiles([r.get("confidence") for r in rows]),
        "seconds": {"median": round(float(np.median([r["seconds"] for r in rows])), 2),
                    "max": round(float(max(r["seconds"] for r in rows)), 2)},
        "total_seconds": round(time.time() - t0, 1),
    }
    (out / "summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    (out / "summary.md").write_text(render(rep), encoding="utf-8")
    fields = ["rel_path", "source", "category", "quality", "sha256", "width", "height", "format", "analysed_as",
              "verdict", "rule", "band_verdict", "reasons", "confidence", "spatial", "tiles", "classical",
              "payload_evidence", "resampling_flagged", "seconds", "error"]
    with open(out / "per_image.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    o = rep["overall"]
    print(f"false alarms {o['stego_detected']}/{o['n']} ({pct(o['false_alarm_rate'])}), uncertain {o['uncertain']}, "
          f"clean {o['clean']}, errors {o['errors']}; wrote {out / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
