"""
Measure payload extraction, content classification and LSB disarm on a manifest split.

For every image: extract a framed sequential payload, classify it, and compare with the
manifest's family label (stego) or expect nothing (clean). For stego images, also disarm
(LSB := 0) and check that no payload or text-like LSB stream remains.

No payload text is written anywhere (antivirus software quarantines it): outputs hold
labels, counts, lengths and SHA-256 hashes only.

    python tools/evaluate_threat_analysis.py --manifest data/processed/manifest_test.csv \
        --out reports/threat_analysis/test [--verdict_sample 100]

`--verdict_sample N` re-runs the full detector on N seeded stego images before and after
disarm (CPU, about 1 s per analysis) to record the verdict change.
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.classical.sequential_lsb import analyze_prefix_lsb_text  # noqa: E402
from app.threat.analyze import CONTENT_TO_DATASET_FAMILY, analyze_payload  # noqa: E402
from app.threat.disarm import disarm_lsb, psnr  # noqa: E402
from app.threat.extract import extract_lsb_payload  # noqa: E402


def wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (round(100 * (c - h), 2), round(100 * (c + h), 2))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--verdict_sample", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    with open(os.path.join(PROJECT_ROOT, args.manifest), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    t0 = time.time()
    per_image, conf = [], Counter()
    psnrs, disarm_fail = [], 0
    for r in rows:
        px = np.array(Image.open(os.path.join(PROJECT_ROOT, r["rel_path"])).convert("RGB"), dtype=np.uint8)
        label, fam = int(r["label"]), r["algorithm"]
        x = extract_lsb_payload(px)
        rec = {"rel_path": r["rel_path"], "label": label, "family": fam, "found": x["found"],
               "content_type": "", "predicted_family": "", "risk_level": "", "layers": "",
               "declared_length": x.get("declared_length", ""), "sha256": x.get("sha256", "")}
        if x["found"]:
            a = analyze_payload(x["payload"])
            rec.update(content_type=a["content_type"], risk_level=a["risk_level"],
                       predicted_family=CONTENT_TO_DATASET_FAMILY.get(a["content_type"], a["content_type"]),
                       layers="|".join(a["decoding_layers"]))
        if label == 1:
            conf[(fam, rec["predicted_family"] if x["found"] else "not_extracted")] += 1
            cleaned = disarm_lsb(px)
            after = extract_lsb_payload(cleaned)
            ev = analyze_prefix_lsb_text(cleaned)["evidence"]
            rec["disarm_ok"] = (not after["found"]) and ev < 5.0
            disarm_fail += not rec["disarm_ok"]
            psnrs.append(psnr(px, cleaned))
        per_image.append(rec)
    elapsed = time.time() - t0

    stego = [p for p in per_image if p["label"] == 1]
    clean = [p for p in per_image if p["label"] == 0]
    fams = sorted({p["family"] for p in stego})
    by_fam = {}
    for fam in fams:
        rs = [p for p in stego if p["family"] == fam]
        ext = sum(p["found"] for p in rs)
        cor = sum(p["predicted_family"] == fam for p in rs)
        by_fam[fam] = {"n": len(rs), "extracted": ext, "extraction_pct": round(100 * ext / len(rs), 2),
                       "extraction_ci95": wilson(ext, len(rs)),
                       "correct_family": cor, "family_accuracy_pct_of_all": round(100 * cor / len(rs), 2),
                       "family_accuracy_pct_of_extracted": round(100 * cor / ext, 2) if ext else None,
                       "risk_levels": dict(Counter(p["risk_level"] for p in rs if p["found"])),
                       "decoding_layers": dict(Counter(p["layers"] for p in rs if p["found"]))}
    ext_all = sum(p["found"] for p in stego)
    cor_all = sum(p["predicted_family"] == p["family"] for p in stego)
    false_ext = sum(p["found"] for p in clean)
    summary = {
        "manifest": args.manifest, "images": len(rows), "stego": len(stego), "clean": len(clean),
        "seconds": round(elapsed, 1),
        "extraction_pct": round(100 * ext_all / max(1, len(stego)), 2),
        "extraction_ci95": wilson(ext_all, len(stego)),
        "family_accuracy_pct_of_all": round(100 * cor_all / max(1, len(stego)), 2),
        "family_accuracy_pct_of_extracted": round(100 * cor_all / max(1, ext_all), 2),
        "clean_false_extractions": false_ext, "clean_false_extraction_ci95": wilson(false_ext, len(clean)),
        "per_family": by_fam,
        "confusion": {f"{t}->{p}": n for (t, p), n in sorted(conf.items())},
        "disarm": {"stego_images": len(stego), "payload_remaining": disarm_fail,
                   "psnr_db_mean": round(float(np.mean(psnrs)), 2) if psnrs else None,
                   "psnr_db_min": round(float(np.min(psnrs)), 2) if psnrs else None},
    }

    if args.verdict_sample:
        from app.ensemble.fusion import EnsembleDetector
        det = EnsembleDetector()
        rng = np.random.default_rng(args.seed)
        pick = [stego[i] for i in rng.choice(len(stego), size=min(args.verdict_sample, len(stego)), replace=False)]
        pick += [clean[i] for i in rng.choice(len(clean), size=min(args.verdict_sample // 4, len(clean)), replace=False)]
        changes = Counter()
        for p in pick:
            px = np.array(Image.open(os.path.join(PROJECT_ROOT, p["rel_path"])).convert("RGB"), dtype=np.uint8)
            before = det.analyze(px, "threat_eval")["verdict"]
            after = det.analyze(disarm_lsb(px), "threat_eval")["verdict"]
            changes[(p["label"], before, after)] += 1
        summary["disarm_verdicts"] = {f"label{l}: {b} -> {a}": n for (l, b, a), n in sorted(changes.items())}

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.out, "per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_image[0].keys()) + (["disarm_ok"] if "disarm_ok" not in per_image[0] else []))
        w.writeheader()
        w.writerows(per_image)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_family"}, indent=1))
    for fam, v in by_fam.items():
        print(fam, v["n"], "extracted", v["extraction_pct"], "family-correct", v["family_accuracy_pct_of_all"], v["risk_levels"])


if __name__ == "__main__":
    main()
