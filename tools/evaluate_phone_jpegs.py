"""Evaluate deployed JPEG verdicts on original bytes from a labelled phone JPEG manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image, JpegImagePlugin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.jpeg_dl.dctr import estimate_quality

LABELS = {"clean", "stego"}
SAMPLING = {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}


def read_manifest(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"path", "label", "device", "source_id"}.issubset(reader.fieldnames or []):
            raise ValueError("manifest requires path,label,device,source_id columns")
        rows = []
        for row in reader:
            label = (row["label"] or "").strip().lower()
            if label not in LABELS or not all((row[k] or "").strip() for k in ("path", "device", "source_id")):
                raise ValueError(f"invalid labelled JPEG record on line {reader.line_num}")
            rows.append({"path": path.parent / row["path"], "label": label,
                         "device": row["device"].strip(), "source_id": row["source_id"].strip()})
    if not rows:
        raise ValueError("no labelled JPEGs found")
    return rows


def jpeg_profile(raw: bytes) -> dict:
    with Image.open(BytesIO(raw)) as image:
        if image.format != "JPEG":
            raise ValueError("input is not a JPEG")
        tables = getattr(image, "quantization", {})
        quality, exact = estimate_quality(tables[0]) if 0 in tables else (None, False)
        return {"mode": image.mode, "width": image.width, "height": image.height,
                "sampling": SAMPLING.get(JpegImagePlugin.get_sampling(image), "grayscale" if image.mode == "L" else "other"),
                "quality": quality, "exact_standard_quality": exact}


def evaluate(client, manifest: list[dict]) -> list[dict]:
    results = []
    seen = set()
    for item in manifest:
        path = item["path"]
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest in seen:
            raise ValueError(f"duplicate JPEG bytes in the manifest: {path.name}")
        seen.add(digest)
        profile = jpeg_profile(raw)
        response = client.post("/analyze", files={"file": (path.name, raw, "image/jpeg")})
        body = response.json()
        decision = body.get("decision", {})
        verdict = body["verdict"] if response.is_success else "ERROR"
        results.append({"sha256": digest, "label": item["label"], "device": item["device"],
                        "source_id": item["source_id"], **profile, "status": response.status_code,
                        "verdict": verdict, "rule": decision.get("rule"),
                        "reasons": decision.get("uncertainty_reasons", []),
                        "policy": decision.get("policy"),
                        "error": None if response.is_success else body.get("detail")})
    return results


def summarize(rows: list[dict]) -> dict:
    def fraction(count: int, total: int):
        return round(count / total, 5) if total else None

    clean = Counter(row["verdict"] for row in rows if row["label"] == "clean")
    stego = Counter(row["verdict"] for row in rows if row["label"] == "stego")
    n_clean, n_stego = sum(clean.values()), sum(stego.values())
    return {"images": len(rows), "source_groups": len({row["source_id"] for row in rows}),
            "clean": dict(clean), "stego": dict(stego),
            "false_stego_rate": fraction(clean["STEGO_DETECTED"], n_clean),
            "false_clean_rate": fraction(stego["CLEAN"], n_stego),
            "stego_detection_rate": fraction(stego["STEGO_DETECTED"], n_stego),
            "decisive_rate": fraction(clean["CLEAN"] + clean["STEGO_DETECTED"] + stego["CLEAN"] + stego["STEGO_DETECTED"], len(rows))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with path,label,device,source_id; paths are relative to the CSV")
    parser.add_argument("--out", type=Path, required=True, help="Destination for the JSON report")
    args = parser.parse_args()
    if args.out.resolve() == args.manifest.resolve():
        parser.error("the report path must differ from the manifest")
    manifest = read_manifest(args.manifest)

    from fastapi.testclient import TestClient

    from app.main import app

    import os
    token = os.environ.get("STEGOSHIELD_API_TOKEN")
    if not token:
        parser.error("Set STEGOSHIELD_API_TOKEN to username:password")
    with TestClient(app, base_url="https://testserver", headers={"Authorization": "Bearer " + token}) as client:
        health = client.get("/health")
        health.raise_for_status()
        rows = evaluate(client, manifest)
    groups = sorted({(row["device"], row["sampling"]) for row in rows})
    report = {"policy": health.json().get("decision_policy"), "overall": summarize(rows),
              "by_device_and_sampling": [
                  {"device": device, "sampling": sampling,
                   **summarize([r for r in rows if (r["device"], r["sampling"]) == (device, sampling)])}
                  for device, sampling in groups], "images": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["overall"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
