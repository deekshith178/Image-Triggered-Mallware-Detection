"""
Generate JPEG stego images from the ALASKA covers with conseal (user-approved 2026-10-22).

For every cover (grayscale JPEG) and method, the luma DCT coefficients are modified by
conseal's embedding simulator at `alpha` bits per non-zero AC coefficient (bpnzAC) and
written with jpeglib using the cover's own quantisation table, so stego and cover differ
only in DCT coefficients:

  J-UNIWARD  conseal.juniward.simulate_single_channel(x0, y0, qt, alpha)   (x0 = decoded pixels)
  UERD       conseal.uerd.simulate_single_channel(y0, qt, alpha)
  nsF5       conseal.nsF5.simulate_single_channel(y0, alpha)

The seed of each image is derived from (cover index, method), so a re-run gives identical
files. Every written file is read back and must reproduce the simulated coefficients.
"Simulation" means the changes follow the optimal-coding probabilities (as in ALASKA2 and
most steganalysis research); no real message is embedded.

  .venv/Scripts/python -I tools/generate_jpeg_stego.py --workers 8

Writes <root>/stego/<METHOD>/<index>.jpg and <root>/stego_manifest.csv (cover, method,
nz_ac, changes, change_rate) plus stego_summary.json. Existing, verified outputs are kept.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHODS = ("JUNIWARD", "UERD", "nsF5")
DEFAULT_ROOT = PROJECT_ROOT / "data" / "raw" / "alaska_qf75_gray512"


def seed_for(index: str, method: str) -> int:
    return int(hashlib.sha256(f"{index}:{method}".encode()).hexdigest()[:8], 16)


def nz_ac(y: np.ndarray) -> int:
    ac = y.copy()
    ac[:, :, 0, 0] = 0
    return int(np.count_nonzero(ac))


def embed(method: str, x0, y0, qt, alpha: float, seed: int) -> np.ndarray:
    import conseal as cl
    if method == "JUNIWARD":
        return cl.juniward.simulate_single_channel(x0=x0, y0=y0, qt=qt, alpha=alpha, seed=seed)
    if method == "UERD":
        return cl.uerd.simulate_single_channel(y0=y0, qt=qt, alpha=alpha, seed=seed)
    if method == "nsF5":
        return cl.nsF5.simulate_single_channel(y0=y0, alpha=alpha, seed=seed)
    raise ValueError(f"unknown method {method}")


def process_cover(args):
    """Embed every method into one cover; returns one record per method."""
    cover_path, root, alpha, methods = args
    import jpeglib
    cover_path, root = Path(cover_path), Path(root)
    index = cover_path.stem
    out = []
    try:
        jpeg0 = jpeglib.read_dct(str(cover_path))
        if jpeg0.Cb is not None or jpeg0.Cr is not None:
            raise ValueError("expected a grayscale JPEG (luma only)")
        y0 = np.array(jpeg0.Y)
        qt = np.array(jpeg0.qt[0])
        x0 = None
        n = nz_ac(y0)
    except Exception as e:
        return [{"cover": index, "method": m, "status": f"cover error: {type(e).__name__}: {e}"} for m in methods]
    for method in methods:
        dest = root / "stego" / method / f"{index}.jpg"
        rec = {"cover": index, "method": method, "nz_ac": n, "alpha_bpnzac": alpha}
        try:
            seed = seed_for(index, method)
            if dest.is_file():
                y1 = np.array(jpeglib.read_dct(str(dest)).Y)
                status = "present"
            else:
                if method == "JUNIWARD" and x0 is None:
                    x0 = jpeglib.read_spatial(str(cover_path), jpeglib.JCS_GRAYSCALE).spatial[..., 0].astype(np.float64)
                y1 = embed(method, x0, y0, qt, alpha, seed)
                jpeg1 = jpeg0.copy()
                jpeg1.Y = y1
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".part.jpg")
                jpeg1.write_dct(str(tmp))
                back = np.array(jpeglib.read_dct(str(tmp)).Y)
                if not np.array_equal(back, y1):
                    tmp.unlink()
                    raise ValueError("written file does not reproduce the simulated coefficients")
                os.replace(tmp, dest)
                status = "written"
            diff = y1.astype(np.int32) - y0.astype(np.int32)
            changes = int(np.count_nonzero(diff))
            rec.update(seed=seed, changes=changes, change_rate=round(changes / max(1, n), 6),
                       max_abs_change=int(np.abs(diff).max()) if changes else 0,
                       dc_changes=int(np.count_nonzero(diff[:, :, 0, 0])), status=status)
            if changes == 0:
                rec["status"] = "no_change"
        except Exception as e:
            rec["status"] = f"error: {type(e).__name__}: {e}"
        out.append(rec)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    ap.add_argument("--alpha", type=float, default=0.4)
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    root = Path(args.root)
    methods = tuple(m.strip() for m in args.methods.split(",") if m.strip())
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise SystemExit(f"unknown methods {sorted(unknown)}")
    covers = sorted((root / "covers").glob("*.jpg"))
    if args.limit:
        covers = covers[:args.limit]
    if not covers:
        raise SystemExit(f"no covers in {root / 'covers'}")
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(str(c), str(root), args.alpha, methods) for c in covers]
        for i, recs in enumerate(pool.map(process_cover, jobs, chunksize=4), 1):
            rows.extend(recs)
            if i % 250 == 0 or i == len(jobs):
                bad = sum(1 for r in rows if r["status"] not in ("written", "present"))
                print(f"  {i}/{len(jobs)} covers  {time.time() - t0:.0f} s  problems {bad}", flush=True)
    fields = ["cover", "method", "alpha_bpnzac", "seed", "nz_ac", "changes", "change_rate",
              "max_abs_change", "dc_changes", "status"]
    with open(root / "stego_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["method"], r["cover"])))
    summary = {"covers": len(covers), "methods": list(methods), "alpha_bpnzac": args.alpha,
               "generator": "conseal simulate_single_channel (jpeglib I/O)", "seconds": round(time.time() - t0, 1)}
    for m in methods:
        rs = [r for r in rows if r["method"] == m and r["status"] in ("written", "present")]
        cr = np.array([r["change_rate"] for r in rs]) if rs else np.array([np.nan])
        summary[m] = {"ok": len(rs), "problems": sum(1 for r in rows if r["method"] == m) - len(rs),
                      "change_rate_median": round(float(np.median(cr)), 5),
                      "change_rate_p5_p95": [round(float(np.percentile(cr, 5)), 5), round(float(np.percentile(cr, 95)), 5)],
                      "max_abs_change": max((r["max_abs_change"] for r in rs), default=None),
                      "dc_changes_total": sum(r["dc_changes"] for r in rs)}
    summary["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (root / "stego_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if all(summary[m]["problems"] == 0 for m in methods) else 1


if __name__ == "__main__":
    sys.exit(main())
