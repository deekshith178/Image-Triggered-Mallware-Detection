"""
Split-hygiene audit over every manifest row (see app/evaluation/split_hygiene.py).

Checks decoded pixels, not files: exact duplicates across train / val / test, perceptual
near-duplicate clean covers across groups (confirmed by PSNR), and that every stego image is
a bit-0-only modification of its listed cover. Also tabulates file-level class confounders.
Writes hashes, counts and positions only; no payload content.

  .venv/Scripts/python tools/audit_split_hygiene.py --workers 8 --out reports/split_hygiene

Outputs: summary.json, summary.md, per_image.csv, near_duplicate_candidates.csv.
Exit code 0 when the pre-registered pass rule holds, 1 otherwise.

The exclusion list used by the evaluation tools (app/evaluation/exclusions.py) is written
with --write_exclusions, or rebuilt from an earlier run's outputs without rescanning:

  .venv/Scripts/python tools/audit_split_hygiene.py --exclusions_from reports/split_hygiene \
      --write_exclusions data/split_exclusions.json
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation import exclusions as ex  # noqa: E402
from app.evaluation import split_hygiene as sh  # noqa: E402

PER_IMAGE_FIELDS = ["rel_path", "group", "manifests", "label", "family", "variant", "cover_id",
                    "readable", "error", "label_matches_folder", "format", "mode", "width",
                    "height", "info_keys", "file_bytes", "pixel_sha256", "phash", "pair_status",
                    "lsb_changed", "high_changed", "last_changed_sample"]
CANDIDATE_FIELDS = ["path_a", "group_a", "path_b", "group_b", "phash_distance", "psnr_db",
                    "confirmed"]


def write_csv(path: Path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _int_or_none(value):
    return None if value in (None, "") else int(float(value))


def load_outputs(out_dir: Path):
    """Records and near-duplicate result of an earlier run, from its CSV/JSON outputs."""
    with open(out_dir / "per_image.csv", newline="", encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    for r in records:
        r["label"] = int(r["label"])
        r["high_changed"] = _int_or_none(r.get("high_changed"))
    with open(out_dir / "near_duplicate_candidates.csv", newline="", encoding="utf-8") as f:
        candidates = list(csv.DictReader(f))
    for c in candidates:
        c["phash_distance"] = int(c["phash_distance"])
        c["psnr_db"] = None if c["psnr_db"] in ("", None) else float(c["psnr_db"])
        c["confirmed"] = c["confirmed"] == "True"
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    near = dict(summary["near_duplicates"], candidates=candidates)
    return records, near, summary["meta"]["run_utc"]


def write_exclusions(path: Path, records, near, run_utc) -> dict:
    data = ex.build_exclusions(records, near, audit_run_utc=run_utc)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}: {len(data['leaked_test_covers'])} leaked test covers, "
          f"{len(data['two_plane_stego'])} two-plane stego images")
    return data


def render_markdown(summary: dict) -> str:
    near = summary["near_duplicates"]
    pairs = summary["pairs"]
    lines = [
        "# Split-hygiene audit",
        "",
        f"Run {summary['meta']['run_utc']} by `tools/audit_split_hygiene.py`; "
        f"{summary['rows']['images']:,} distinct images from manifests "
        f"{', '.join(summary['meta']['manifests'])}. Decoded with Pillow `convert('RGB')` "
        "(alpha dropped), as the detectors decode.",
        "",
        f"**Result: {'PASS' if summary['passed'] else 'FAIL'}** under the rule fixed before the run "
        "(all rows readable, labels match folders, no cross-group exact duplicate, no confirmed "
        "cross-group near duplicate, every stego row a valid pair).",
        "",
        "| Check | Result |",
        "|---|---|",
    ]
    lines += [f"| {k.replace('_', ' ')} | {'pass' if v else '**FAIL**'} |"
              for k, v in summary["checks"].items()]
    lines += ["", "## Rows", "", "| Group / class | Images |", "|---|---|"]
    lines += [f"| {k} | {v:,} |" for k, v in sorted(summary["rows"]["by_group_label"].items())]
    lines += [
        "", "## Exact pixel duplicates", "",
        f"- Across groups: **{len(summary['exact_duplicates']['cross_group'])}**.",
        f"- Within a group (not leakage, listed for information): "
        f"{summary['exact_duplicates']['within_group_count']}.",
        "", "## Near-duplicate clean covers across groups", "",
        f"- Covers per group: {near['covers_per_group']}; {near['pairs_compared']:,} cross-group pairs compared.",
        f"- Candidates: perceptual-hash distance <= {near['candidate_max_distance']} of 64 bits. "
        f"Confirmed: PSNR >= {near['min_psnr_db']} dB on the RGB arrays.",
        f"- Candidates found: {sum(int(v) for d, v in near['distance_histogram'].items() if int(d) <= near['candidate_max_distance'])}; "
        f"confirmed: **{near['confirmed']}**.",
        "", "| pHash distance | cross-group pairs |", "|---|---|",
    ]
    lines += [f"| {d} | {v:,} |" for d, v in near["distance_histogram"].items()]
    lsb = pairs["lsb_changed"]
    lines += [
        "", "## Cover / stego pairs", "",
        "| Pair status | Stego images |", "|---|---|",
    ]
    lines += [f"| {k} | {v:,} |" for k, v in pairs["status_counts"].items()]
    if lsb:
        lines += ["", f"Valid pairs change {lsb['min']:,} to {lsb['max']:,} LSB samples "
                      f"(median {lsb['median']:,.0f})."]
    lines += ["", "## File-level properties per class (known confounders)", "",
              "| Group / class | n | format | mode | dimensions | metadata keys | file bytes min / median / max |",
              "|---|---|---|---|---|---|---|"]
    for key, c in summary["composition"].items():
        fb = c["file_bytes"]
        lines.append(f"| {key} | {c['n']:,} | {c['format']} | {c['mode']} | {c['dimensions']} | "
                     f"{c['info_keys']} | {fb['min']:,} / {fb['median']:,.0f} / {fb['max']:,} |")
    lines += ["", "Files: `summary.json`, `per_image.csv` (hashes and counts only), "
                  "`near_duplicate_candidates.csv`.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest_dir", default=str(PROJECT_ROOT / "data" / "processed"))
    ap.add_argument("--manifests", default=",".join(sh.DEFAULT_MANIFESTS),
                    help="comma-separated manifest names; groups follow DEFAULT_MANIFESTS")
    ap.add_argument("--root", default=str(PROJECT_ROOT), help="base for relative manifest paths")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "split_hygiene"))
    ap.add_argument("--write_exclusions", default=None,
                    help="also write the evaluation exclusion list (e.g. data/split_exclusions.json)")
    ap.add_argument("--exclusions_from", default=None,
                    help="skip the scan: build --write_exclusions from this earlier output folder")
    args = ap.parse_args(argv)

    if args.exclusions_from:
        if not args.write_exclusions:
            ap.error("--exclusions_from needs --write_exclusions")
        records, near, run_utc = load_outputs(Path(args.exclusions_from))
        write_exclusions(Path(args.write_exclusions), records, near, run_utc)
        return 0

    names = [n.strip() for n in args.manifests.split(",") if n.strip()]
    manifests = {n: sh.DEFAULT_MANIFESTS.get(n, n) for n in names}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rows = sh.load_rows(Path(args.manifest_dir), manifests)
    print(f"{len(rows):,} distinct images from {names}", flush=True)
    records = sh.scan(rows, root=Path(args.root), workers=args.workers)
    t_scan = time.time() - t0
    print(f"scanned in {t_scan:.0f} s", flush=True)
    near = sh.find_near_duplicates(records, root=Path(args.root))
    summary = sh.summarize(records, near)
    summary["meta"] = {"run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "manifests": names, "groups": manifests,
                       "phash_candidate_max_distance": sh.PHASH_CANDIDATE_MAX_DISTANCE,
                       "near_duplicate_min_psnr_db": sh.NEAR_DUPLICATE_MIN_PSNR_DB,
                       "scan_seconds": round(t_scan, 1),
                       "total_seconds": round(time.time() - t0, 1), "workers": args.workers}

    with open(out / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    (out / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    write_csv(out / "per_image.csv", sorted(records, key=lambda r: r["rel_path"]), PER_IMAGE_FIELDS)
    write_csv(out / "near_duplicate_candidates.csv", near["candidates"], CANDIDATE_FIELDS)
    if args.write_exclusions:
        write_exclusions(Path(args.write_exclusions), records, near, summary["meta"]["run_utc"])

    print(json.dumps({"passed": summary["passed"], "checks": summary["checks"]}, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
