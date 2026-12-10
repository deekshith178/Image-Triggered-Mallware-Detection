"""
Download a seeded subset of ALASKA v2 JPEG covers (user-approved 2026-10-22).

Source: https://alaska.utt.fr/DATASETS/<set>/<5-digit index>.jpg (one file per image; the
official .sh scripts are not run). Licence: CC BY-NC-ND 4.0 (research and education with
credit; no commercial use; no redistribution of derived material). Files stay local in
data/raw/ (gitignored).

Polite by design: a few connections at a time, files already present are skipped, failures
are retried with back-off and then recorded, never retried in a tight loop.
Each file must decode as a JPEG of the expected size and mode, else it is deleted and recorded.

  .venv/Scripts/python tools/download_alaska_covers.py --count 18000 --workers 4

Writes <out>/covers/<index>.jpg and <out>/download_manifest.csv (index, file, bytes, sha256,
status) plus download_summary.json.
"""

import argparse
import csv
import hashlib
import io
import json
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE = "https://alaska.utt.fr/DATASETS"
DEFAULT_SET = "ALASKA_v2_JPG_512_QF75_GrayScale"
MAX_INDEX = 80005
SEED = 42
MAX_BYTES = 4 << 20
USER_AGENT = "StegoShield-research-downloader/1.0 (university project; polite, resumable)"


def sample_indices(count: int, seed: int = SEED, max_index: int = MAX_INDEX):
    return sorted(random.Random(seed).sample(range(1, max_index + 1), count))


def check_jpeg(data: bytes, size: int, mode: str) -> str:
    """'' if the bytes are a JPEG of the expected size and mode, else the problem."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            if (im.format or "").upper() != "JPEG":
                return f"not a JPEG ({im.format})"
            if im.size != (size, size) or im.mode != mode:
                return f"unexpected {im.size} {im.mode}"
            im.load()
    except Exception as e:
        return f"undecodable: {type(e).__name__}"
    return ""


def fetch(index: int, dataset: str, dest: Path, size: int, mode: str, retries: int = 3):
    name = f"{index:05d}.jpg"
    path = dest / name
    if path.is_file():
        data = path.read_bytes()
        problem = check_jpeg(data, size, mode)
        if not problem:
            return {"index": index, "file": name, "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(), "status": "present"}
        path.unlink()
    url = f"{BASE}/{dataset}/{name}"
    last = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                return {"index": index, "file": name, "bytes": len(data), "sha256": "", "status": "too_large"}
            problem = check_jpeg(data, size, mode)
            if problem:
                return {"index": index, "file": name, "bytes": len(data), "sha256": "", "status": problem}
            tmp = path.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(path)
            return {"index": index, "file": name, "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(), "status": "downloaded"}
        except urllib.error.HTTPError as e:
            last = f"http {e.code}"
            if e.code == 404:
                break
        except Exception as e:
            last = f"{type(e).__name__}"
        time.sleep(2 ** attempt * 2)
    return {"index": index, "file": name, "bytes": 0, "sha256": "", "status": f"failed: {last}"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=DEFAULT_SET)
    ap.add_argument("--count", type=int, default=18000)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--mode", default="L")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data" / "raw" / "alaska_qf75_gray512"))
    args = ap.parse_args(argv)
    if args.workers > 8:
        raise SystemExit("at most 8 connections, to stay polite to the ALASKA server")
    out = Path(args.out)
    dest = out / "covers"
    dest.mkdir(parents=True, exist_ok=True)
    indices = sample_indices(args.count)
    t0 = time.time()
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for n, r in enumerate(pool.map(lambda i: fetch(i, args.dataset, dest, args.size, args.mode), indices), 1):
            rows.append(r)
            if n % 500 == 0 or n == len(indices):
                ok = sum(x["status"] in ("downloaded", "present") for x in rows)
                print(f"  {n}/{len(indices)}  ok {ok}  {time.time() - t0:.0f} s", flush=True)
    with open(out / "download_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["index", "file", "bytes", "sha256", "status"])
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["status"] in ("downloaded", "present")]
    summary = {"dataset": args.dataset, "source": f"{BASE}/{args.dataset}/", "licence": "CC BY-NC-ND 4.0",
               "requested": len(indices), "ok": len(ok), "bytes": sum(r["bytes"] for r in ok),
               "seed": SEED, "index_range": [1, MAX_INDEX],
               "problems": {s: sum(1 for r in rows if r["status"] == s) for s in
                            sorted({r["status"] for r in rows} - {"downloaded", "present"})},
               "seconds": round(time.time() - t0, 1), "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if len(ok) == len(indices) else 1


if __name__ == "__main__":
    sys.exit(main())
