"""Replay labelled RGB PNGs through the local API. Source independence needs manual verification."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from tools.evaluate_phone_jpegs import summarize


def evaluate(client, manifest, excluded_sources):
    """Manifest paths are relative to the CSV. Keep paired images in one source group."""
    seen = set()
    rows = []
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "source_id", "label"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("expected path,source_id,label")
        for item in reader:
            source = (item["source_id"] or "").strip()
            label = (item["label"] or "").strip()
            if not source or not item["path"] or label not in {"clean", "stego"}:
                raise ValueError(f"invalid row {reader.line_num}")
            if source in excluded_sources:
                raise ValueError(f"previously used source {source}")
            path = manifest.parent / item["path"]
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw)) as image:
                if image.format != "PNG" or image.mode != "RGB" or image.is_animated:
                    raise ValueError(f"expected a static RGB PNG at row {reader.line_num}")
                key = (image.size, hashlib.sha256(image.tobytes()).hexdigest())
            if key in seen:
                raise ValueError(f"duplicate pixels at row {reader.line_num}")
            seen.add(key)
            response = client.post("/analyze", files={"file": (path.name, raw, "image/png")})
            verdict = response.json()["verdict"] if response.is_success else "ERROR"
            if response.is_success and verdict not in {"CLEAN", "STEGO_DETECTED", "UNCERTAIN"}:
                raise ValueError(f"unexpected verdict {verdict}")
            rows.append(dict(source_id=source, label=label, sha256=hashlib.sha256(raw).hexdigest(),
                             status=response.status_code, verdict=verdict))
    if {r["label"] for r in rows} != {"clean", "stego"}:
        raise ValueError("both clean and stego samples are required")
    summary = summarize(rows)
    for label in ("clean", "stego"):
        counts = summary[label]
        summary[label + "_uncertain_rate"] = counts.get("UNCERTAIN", 0) / sum(counts.values())
    summary["errors"] = sum(r["verdict"] == "ERROR" for r in rows)
    return {"overall": summary, "images": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="CSV with path,source_id,label (clean or stego)")
    parser.add_argument("--exclude", type=Path, required=True, help="Previously used source IDs, one per line")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    excluded = {s.strip() for s in args.exclude.read_text(encoding="utf-8-sig").splitlines() if s.strip()}
    if not excluded:
        parser.error("provide a nonempty source exclusion list")
    from fastapi.testclient import TestClient
    from app.main import app

    import os
    token = os.environ.get("STEGOSHIELD_API_TOKEN")
    if not token:
        parser.error("Set STEGOSHIELD_API_TOKEN to username:password")
    with TestClient(app, base_url="https://testserver", headers={"Authorization": "Bearer " + token}) as client:
        client.get("/ready").raise_for_status()
        report = evaluate(client, args.manifest, excluded)
        report["policy"] = client.get("/health").json()["decision_policy"]
    report["excluded_source_list_sha256"] = hashlib.sha256(args.exclude.read_bytes()).hexdigest()
    report["scope"] = "Source IDs checked against supplied list only. Verify provenance separately."
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report["overall"], indent=2))
    return int(bool(report["overall"]["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
