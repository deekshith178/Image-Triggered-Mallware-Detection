"""
StegoShield_Colab_JPEG.ipynb (tools/build_colab_jpeg_notebook.py) and the dataset packager
(tools/package_jpeg_dataset.py). The notebook is executed end to end on CPU with a tiny
synthetic dataset (SMOKE mode): plumbing only, the numbers mean nothing.
"""

import csv
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.checkpoints import load_checkpoint
from app.jpeg_dl import predict as jp
from tools import build_colab_jpeg_notebook as builder
from tools import package_jpeg_dataset as pack

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHODS = ("JUNIWARD", "UERD", "nsF5")


def gray(seed, size=288):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    a = 120 + 60 * np.sin(x / (6 + seed % 5) + seed) * np.cos(y / 9) + rng.normal(0, 10, (size, size))
    return np.clip(a, 0, 255).astype(np.uint8)


def jpeg_bytes(arr, quality=75):
    buf = io.BytesIO()
    Image.fromarray(arr, "L").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def make_root(root: Path, n=12, duplicate=False):
    """covers/, stego/<M>/ and a stego_manifest.csv like tools/generate_jpeg_stego.py writes."""
    rows = []
    for i in range(n):
        c = f"{i + 1:05d}"
        base = gray(0 if (duplicate and i == 1) else i)
        (root / "covers").mkdir(parents=True, exist_ok=True)
        (root / "covers" / f"{c}.jpg").write_bytes(jpeg_bytes(base))
        for k, m in enumerate(METHODS):
            noisy = np.clip(base.astype(int) + np.random.default_rng(100 * i + k).integers(-3, 4, base.shape), 0, 255)
            (root / "stego" / m).mkdir(parents=True, exist_ok=True)
            (root / "stego" / m / f"{c}.jpg").write_bytes(jpeg_bytes(noisy.astype(np.uint8)))
            rows.append({"cover": c, "method": m, "status": "written"})
    with open(root / "stego_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cover", "method", "status"])
        w.writeheader()
        w.writerows(rows)
    return root


# --- notebook file -------------------------------------------------------------------------

def test_notebook_is_current_and_compiles():
    built = builder.build()
    on_disk = json.loads((PROJECT_ROOT / "StegoShield_Colab_JPEG.ipynb").read_text(encoding="utf-8"))
    assert built == on_disk, "regenerate with python tools/build_colab_jpeg_notebook.py"
    for cell in built["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), "cell", "exec")


def test_notebook_embeds_the_service_model_verbatim():
    code = ["".join(c["source"]) for c in builder.build()["cells"] if c["cell_type"] == "code"]
    embedded = next(src for src in code if src.startswith("SOURCES = "))
    sources = json.loads(embedded[len("SOURCES = "):embedded.index("\n\nSRC = ")])
    assert sources["app/jpeg_dl/model.py"] == (PROJECT_ROOT / "app" / "jpeg_dl" / "model.py").read_text(encoding="utf-8")


# --- packager ------------------------------------------------------------------------------

def test_package_groups_near_duplicates_and_writes_the_zip(tmp_path):
    root = make_root(tmp_path / "alaska", n=12, duplicate=True)
    out_zip = tmp_path / "alaska_jpeg_stego.zip"
    assert pack.main(["--root", str(root), "--zip", str(out_zip), "--workers", "1"]) == 0
    rows = list(csv.DictReader(open(root / "splits.csv")))
    assert len(rows) == 12 * 4
    by_cover = {}
    for r in rows:
        by_cover.setdefault(r["cover"], set()).add(r["split"])
    assert all(len(s) == 1 for s in by_cover.values())          # cover and stego share a split
    group = {r["cover"]: r["group"] for r in rows}
    assert group["00001"] == group["00002"]                     # the planted near-duplicate
    assert {r["split"] for r in rows} == {"train", "val", "test"}
    names = zipfile.ZipFile(out_zip).namelist()
    assert "alaska_jpeg/splits.csv" in names and "alaska_jpeg/README.txt" in names
    assert "alaska_jpeg/stego/nsF5/00003.jpg" in names and all(n.startswith("alaska_jpeg/") for n in names)
    summary = json.loads((root / "package_summary.json").read_text())
    assert summary["near_duplicate_pairs_confirmed"] >= 1 and summary["images"] == 48


def test_package_needs_verified_stego(tmp_path):
    root = make_root(tmp_path / "alaska", n=3)
    with open(root / "stego_manifest.csv", "w", newline="") as f:
        f.write("cover,method,status\n00001,UERD,error: x\n")
    with pytest.raises(SystemExit, match="no cover"):
        pack.main(["--root", str(root), "--zip", str(tmp_path / "z.zip"), "--workers", "1"])


# --- notebook execution --------------------------------------------------------------------

def run_notebook(env):
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        ns = {"__name__": "__main__"}
        for cell in builder.build()["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), "cell", "exec"), ns)
        return ns
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_notebook_smoke_run_exports_a_checkpoint_the_service_loads(tmp_path):
    root = make_root(tmp_path / "alaska", n=12)
    data_zip = tmp_path / "alaska_jpeg_stego.zip"
    pack.main(["--root", str(root), "--zip", str(data_zip), "--workers", "1"])
    out = tmp_path / "out"
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_JPEG_ZIP": str(data_zip), "STEGOSHIELD_JPEG_OUT": str(out),
           "STEGOSHIELD_JPEG_WORK": str(tmp_path / "work")}
    ns = run_notebook(env)
    assert set(ns["RESULTS"]) == {"A", "B"} and ns["CHOSEN"] in ("A", "B")
    ckpt = load_checkpoint(str(out / "jpeg_dl.pt"))              # the service's restricted loader
    assert ckpt["in_channels"] == 1 and ckpt["img_size"] == 256 and ckpt["arch"] == "JPEGNet"
    assert ckpt["highpass"] == (ns["CHOSEN"] == "B") and len(ckpt["history"]) == 2
    report = json.loads((out / "jpeg_test_results.json").read_text())
    assert set(report["test"]["per_method"]) == set(METHODS) and report["test"]["overall"]["n_cover"] > 0
    jp._JPEG_MODEL_CACHE.clear()
    image = tmp_path / "x.jpg"
    image.write_bytes(jpeg_bytes(gray(99)))
    res = jp.predict_jpeg_dl(str(image), model_path=str(out / "jpeg_dl.pt"))
    assert res["weights_loaded"] is True and res["model"] == "JPEGNet"
    jp._JPEG_MODEL_CACHE.clear()
    # Running again resumes from the saved state instead of training again.
    ns2 = run_notebook(env)
    for name in ("A", "B"):
        assert ns2["RESULTS"][name]["history"] == ns["RESULTS"][name]["history"]


def test_notebook_refuses_a_zip_with_escaping_paths(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("alaska_jpeg/../evil.txt", "x")
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_JPEG_ZIP": str(bad), "STEGOSHIELD_JPEG_OUT": str(tmp_path / "o"),
           "STEGOSHIELD_JPEG_WORK": str(tmp_path / "w")}
    with pytest.raises(ValueError, match="unexpected path"):
        run_notebook(env)
    assert not (tmp_path / "evil.txt").exists()
