"""
Extract the per-image detector outputs that the final-verdict decision policy consumes.

The decision policy (app/ensemble/decision_policy.py) only needs three numbers per image:
the classical consensus vote, the spatial (SRNet) max-over-tiles score and the
payload-structure text evidence E. Recording them once per image lets every candidate
policy be fitted on validation data and compared on the same held-out test images
without re-running the networks (tools/evaluate_decision_policy.py).

The parts are computed by the same functions EnsembleDetector.analyze uses:
  classical  EnsembleDetector._run_classical (luma vote + per-channel RS escalation)
  payload    EnsembleDetector._run_payload_structure (prefix_lsb_text)
  spatial    app.spatial_dl.predict_spatial_dl(tiled=True) with the configured checkpoint
             (max over non-uniform tiles; `spatial_tiles_skipped` counts near-uniform tiles,
             `spatial_not_applicable` is set when every tile was skipped)

`--parts` lets the network part run in the GPU venv while the numpy parts run on CPU
(project rule: GPU only for large, simple model inference). Rows are appended and an
interrupted run resumes: images already in the output CSV are skipped.

Usage:
  .venv/Scripts/python tools/extract_decision_components.py --manifest data/processed/manifest_val.csv \
      --parts classical,payload --out reports/decision_policy/components_val_classical.csv
  .venv-gpu/Scripts/python tools/extract_decision_components.py --manifest data/processed/manifest_val.csv \
      --parts spatial --out reports/decision_policy/components_val_spatial.csv
"""

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.dataset import resolve_image_path  # noqa: E402

PART_COLUMNS = {
    "classical": ["classical_vote", "classical_consensus", "classical_rs_estimate",
                  "classical_error"],
    "payload": ["payload_evidence", "payload_error"],
    "spatial": ["spatial_score", "spatial_tiles", "spatial_tiles_skipped", "spatial_not_applicable",
                "spatial_error"],
}
BASE_COLUMNS = ["rel_path", "label", "algorithm", "variant", "cover_id", "height", "width",
                "seconds"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _fmt(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if not math.isfinite(value) else repr(value)
    return value


def extract_row(rgb: np.ndarray, parts, spatial_model_path: str, plain_max: bool = False) -> dict:
    row = {}
    if "classical" in parts or "payload" in parts:
        # Imported lazily: the GPU venv has no matplotlib, which app.explain needs.
        from app.ensemble.fusion import EnsembleDetector
    if "classical" in parts:
        luma = np.array(Image.fromarray(rgb).convert("L"), dtype=np.uint8)
        branch, vote, error = EnsembleDetector._run_classical(rgb, luma)
        row.update(classical_vote=vote, classical_consensus=branch.get("consensus_verdict"),
                   classical_rs_estimate=branch.get("estimated_payload"),
                   classical_error=error or "")
    if "payload" in parts:
        branch, _, error = EnsembleDetector._run_payload_structure(rgb, False)
        row.update(payload_evidence=branch.get("evidence"), payload_error=error or "")
    if "spatial" in parts:
        from app.spatial_dl import predict_spatial_dl
        try:
            kw = {"near_uniform_min_fraction": None} if plain_max else {}
            res = predict_spatial_dl(rgb, model_path=spatial_model_path, tiled=True, **kw)
            if not res.get("weights_loaded"):
                raise RuntimeError("no trained spatial checkpoint")
            row.update(spatial_score=None if res["score"] is None else float(res["score"]),
                       spatial_tiles=res["tiles_scored"],
                       spatial_tiles_skipped=len(res.get("skipped_tiles", [])),
                       spatial_not_applicable=res.get("excluded_reason") or "",
                       spatial_error="")
        except Exception as e:  # recorded, never silently scored
            row.update(spatial_score=None, spatial_tiles=None, spatial_tiles_skipped=None,
                       spatial_not_applicable="", spatial_error=str(e))
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--parts", required=True, help="comma list of classical,payload,spatial")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spatial_model", default="models/spatial_srnet.pt")
    ap.add_argument("--spatial_plain_max", action="store_true",
                    help="score the spatial part with the plain max over all tiles (comparison "
                         "only; the API and the shipped policy skip near-uniform tiles)")
    ap.add_argument("--limit", type=int, default=None, help="first N manifest rows (smoke runs)")
    args = ap.parse_args(argv)

    parts = [p.strip() for p in args.parts.split(",") if p.strip()]
    unknown = set(parts) - set(PART_COLUMNS)
    if unknown:
        ap.error(f"unknown parts {sorted(unknown)}")

    manifest = Path(args.manifest)
    if not manifest.is_absolute():
        manifest = PROJECT_ROOT / manifest
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[:args.limit]

    out = Path(args.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = BASE_COLUMNS + [c for p in parts for c in PART_COLUMNS[p]]
    done = set()
    if out.is_file():
        with open(out, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != columns:
                ap.error(f"{out} exists with different columns; choose another --out")
            done = {r["rel_path"] for r in reader}

    meta_path = out.with_suffix(".meta.json")
    meta = {"manifest": (manifest.relative_to(PROJECT_ROOT) if manifest.is_relative_to(PROJECT_ROOT) else manifest).as_posix(),
            "manifest_rows": len(rows), "parts": parts, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "python": sys.version.split()[0], "argv": sys.argv[1:]}
    if "spatial" in parts:
        import torch
        from app.spatial_dl.predict import NEAR_UNIFORM_MIN_FRACTION
        model_path = Path(args.spatial_model)
        model_path = model_path if model_path.is_absolute() else PROJECT_ROOT / model_path
        meta.update(spatial_model=model_path.name, spatial_model_sha256=sha256_file(model_path),
                    spatial_aggregation=("max over tiles" if args.spatial_plain_max else
                                         "max over non-uniform tiles"),
                    near_uniform_min_fraction=(None if args.spatial_plain_max else
                                               NEAR_UNIFORM_MIN_FRACTION),
                    torch=torch.__version__, device="cuda" if torch.cuda.is_available() else "cpu")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    todo = [r for r in rows if r["rel_path"] not in done]
    print(f"{len(rows)} rows, {len(done)} already done, {len(todo)} to run; parts={parts}", flush=True)
    t_start = time.time()
    with open(out, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if not done:
            writer.writeheader()
        for i, r in enumerate(todo, 1):
            t0 = time.perf_counter()
            path = resolve_image_path(r["rel_path"])
            # Pixel arrays only: clean files are RGBA with metadata and stego files RGB, so
            # any file-level feature would separate the classes for the wrong reason.
            rgb = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
            row = extract_row(rgb, parts, args.spatial_model, args.spatial_plain_max)
            row.update(rel_path=r["rel_path"], label=r["label"], algorithm=r["algorithm"],
                       variant=r["variant"], cover_id=r["cover_id"], height=rgb.shape[0],
                       width=rgb.shape[1], seconds=round(time.perf_counter() - t0, 4))
            writer.writerow({k: _fmt(row.get(k)) for k in columns})
            if i % 200 == 0 or i == len(todo):
                f.flush()
                rate = (time.time() - t_start) / i
                print(f"{i}/{len(todo)}  {rate:.3f} s/img  eta {rate * (len(todo) - i) / 60:.1f} min",
                      flush=True)
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
