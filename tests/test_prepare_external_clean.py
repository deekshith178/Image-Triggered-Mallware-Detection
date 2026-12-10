"""
tools/prepare_external_clean.py: safe extraction (only expected member names), overlap
dropping against NINJA and the project covers, and the seeded grouped split.
"""

import csv
import io
import json
import zipfile

import numpy as np
from PIL import Image

from tools import prepare_external_clean as tool


def picture(seed, n=64):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n]
    f = rng.uniform(0.05, 0.4, 3)
    base = 128 + 70 * np.sin(f[0] * x + f[1] * y) + 40 * np.cos(f[2] * x)
    return np.clip(np.stack([base, base * 0.8 + 20, 255 - base], -1), 0, 255).astype(np.uint8)


def encode(arr, fmt):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt, **({"quality": 95} if fmt == "JPEG" else {}))
    return buf.getvalue()


def build(tmp_path):
    dl = tmp_path / "downloads"
    shared = picture(999)
    with zipfile.ZipFile((dl / "coco_val2017").mkdir(parents=True) or dl / "coco_val2017" / "val2017.zip", "w") as z:
        for i in range(6):
            z.writestr(f"val2017/{i:012d}.jpg", encode(picture(i), "JPEG"))
        z.writestr("val2017/000000000099.jpg", encode(shared, "JPEG"))      # same picture as a project cover
        z.writestr("../evil.jpg", b"x")
        z.writestr("val2017/sub/000000000007.jpg", encode(picture(7), "JPEG"))
        z.writestr("val2017/readme.txt", b"hello")
    for key, folder in (("div2k_train_hr", "DIV2K_train_HR"), ("div2k_valid_hr", "DIV2K_valid_HR")):
        (dl / key).mkdir(parents=True)
        with zipfile.ZipFile(dl / key / f"{folder}.zip", "w") as z:
            for i in range(2):
                z.writestr(f"{folder}/{(1 if key.endswith('train_hr') else 801) + i:04d}.png",
                           encode(picture(100 + i + (10 if 'valid' in key else 0)), "PNG"))
    ninja = tmp_path / "NINJA" / "Raw" / "Cover" / "QF90" / "Camera"
    ninja.mkdir(parents=True)
    Image.fromarray(picture(500)).save(ninja / "000001.jpg", quality=90)
    proc = tmp_path / "processed"
    proc.mkdir()
    cover = tmp_path / "proj" / "cover.png"
    cover.parent.mkdir()
    Image.fromarray(shared).save(cover)
    for name in ("train", "val", "test"):
        with open(proc / f"manifest_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rel_path", "label"])
            if name == "train":
                w.writerow([str(cover), 0])
    return dl, proc, tmp_path / "NINJA"


def test_prepare_end_to_end(tmp_path):
    dl, proc, ninja = build(tmp_path)
    dest, out = tmp_path / "independent_clean", tmp_path / "out"
    assert tool.main(["--downloads", str(dl), "--dest", str(dest), "--ninja", str(ninja),
                      "--manifest_dir", str(proc), "--out", str(out), "--workers", "1"]) == 0
    assert not (tmp_path / "evil.jpg").exists() and not (dest / "evil.jpg").exists()
    assert sorted(p.name for p in (dest / "coco_val2017").iterdir()) == [f"{i:012d}.jpg" for i in range(6)] + ["000000000099.jpg"]
    assert sorted(p.name for p in (dest / "div2k").iterdir()) == ["0001.png", "0002.png", "0801.png", "0802.png"]
    s = json.loads((out / "prepare_summary.json").read_text())
    assert s["archives"]["coco_val2017"]["other_members_skipped"] == 3 and len(s["archives"]["coco_val2017"]["sha256"]) == 64
    assert s["dropped"] == {"total": 1, "matched_ninja": 0, "matched_project": 1}
    with open(dest / "fit_val_manifest.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10 and "coco_val2017/000000000099.jpg" not in {r["rel_path"] for r in rows}
    assert {r["split"] for r in rows} == {"fit", "val"}
    assert sum(r["dataset"] == "div2k" for r in rows) == 4
    # Seeded: a second run gives the same split.
    tool.main(["--downloads", str(dl), "--dest", str(dest), "--ninja", str(ninja),
               "--manifest_dir", str(proc), "--out", str(out), "--workers", "1"])
    with open(dest / "fit_val_manifest.csv", encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == rows
