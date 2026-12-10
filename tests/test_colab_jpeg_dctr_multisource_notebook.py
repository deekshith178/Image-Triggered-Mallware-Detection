"""
StegoShield_Colab_JPEG_DCTR_multisource.ipynb (tools/build_colab_jpeg_dctr_multisource_notebook.py):
the file is current, embeds the service's code verbatim, refuses the untouched test zip, and runs
end to end on tiny data (ALASKA-like zip + two new sources), exporting a model the service loads,
real stego images and per-source results. A second run makes nothing again.
"""

import csv
import io
import json
import os
import zipfile
from pathlib import Path

import jpeglib
import numpy as np
import pytest
from PIL import Image

from app.jpeg_dl import dctr_detector
from tests.test_colab_jpeg_notebook import gray, make_root
from tools import build_colab_jpeg_dctr_multisource_notebook as builder
from tools import package_jpeg_dataset as pack

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_notebook_is_current_and_embeds_sources():
    built = builder.build()
    path = PROJECT_ROOT / "StegoShield_Colab_JPEG_DCTR_multisource.ipynb"
    assert built == json.loads(path.read_text(encoding="utf-8")), \
        "regenerate with python tools/build_colab_jpeg_dctr_multisource_notebook.py"
    code = ["".join(c["source"]) for c in built["cells"] if c["cell_type"] == "code"]
    for src in code:
        compile(src, "cell", "exec")
    embedded = next(s for s in code if s.startswith("SOURCES = "))
    sources = json.loads(embedded[len("SOURCES = "):embedded.index("\n\nSRC = ")])
    for rel in builder.EMBEDDED:
        assert sources[rel] == (PROJECT_ROOT / rel).read_text(encoding="utf-8")


def run(env):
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
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def source_zip(path, kind):
    """A BOSSbase-like zip (512 px PGM) or a COCO-like zip (colour JPEGs of other sizes)."""
    with zipfile.ZipFile(path, "w") as z:
        for i in range(8):
            buf = io.BytesIO()
            if kind == "pgm":
                Image.fromarray(gray(30 + i, size=512), "L").save(buf, format="PPM")
                z.writestr(f"BOSSbase_1.01/{i + 1}.pgm", buf.getvalue())
            else:
                g = gray(60 + i, size=600)[:480, :]
                rgb = np.stack([g, np.roll(g, 7, 1), np.roll(g, 13, 0)], -1)
                Image.fromarray(rgb, "RGB").save(buf, format="JPEG", quality=90)
                z.writestr(f"train2017/{i:012d}.jpg", buf.getvalue())
        z.writestr("__MACOSX/._junk.jpg", b"junk")
    return path


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ms")
    root = make_root(tmp / "alaska", n=16)
    alaska_zip = tmp / "alaska_jpeg_stego.zip"
    pack.main(["--root", str(root), "--zip", str(alaska_zip), "--workers", "1"])
    new = {"bossbase": str(source_zip(tmp / "BOSSbase_1.01.zip", "pgm")),
           "coco_train2017": str(source_zip(tmp / "train2017.zip", "jpg"))}
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_JPEG_ZIP": str(alaska_zip), "STEGOSHIELD_JPEG_OUT": str(tmp / "out"),
           "STEGOSHIELD_JPEG_WORK": str(tmp / "w"), "STEGOSHIELD_NEW_SOURCES": json.dumps(new)}
    return tmp, env, run(env)


def test_smoke_run_exports_a_model_and_per_source_results(smoke):
    tmp, env, ns = smoke
    out = tmp / "out"
    model = dctr_detector.load_model(str(out / "jpeg_dctr.npz"))
    assert model.mode == "global" and model.meta["qualities"] == [75] and model.meta["payloads_bpnzac"] == [0.1, 0.2, 0.4]
    report = json.loads((out / "jpeg_dctr_multisource_results.json").read_text())
    assert set(report["test"]["by_source"]) == {"alaska", "bossbase", "coco_train2017"}
    assert report["model_sha256"] == model.sha256 and len(report["grid"]) == 4
    assert {"stego_line", "clean_line", "stego_by_source", "clean_by_source_method"} <= set(report["lines"])
    assert report["sources"]["bossbase"]["used"] == 6 and report["sources"]["coco_train2017"]["images_in_zip"] == 8
    # every split has every source, and no cover is in two splits
    for split in ("train", "val", "test"):
        assert {r["source"] for r in ns["META"][split]} == {"alaska", "bossbase", "coco_train2017"}
    # train covers carry one stego version, val/test covers all three
    new = [r for r in ns["NEW_ROWS"] if r["source"] == "bossbase"]
    per_cover = {}
    for r in new:
        per_cover.setdefault((r["split"], r["cover"]), []).append(r["method"])
    for (split, _), methods in per_cover.items():
        assert len(methods) == (2 if split == "train" else 4) and methods[0] == "cover"
    assert {r["payload"] for r in new if r["label"]} <= {0.1, 0.2, 0.4}
    with open(out / "multisource_scores.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["split"] for r in rows} == {"val", "test"} and all(0 <= float(r["score"]) <= 1 for r in rows)


def test_eval_images_are_real_in_scope_stego(smoke):
    tmp, _, ns = smoke
    with zipfile.ZipFile(tmp / "out" / "multisource_eval_images.zip") as z:
        names = z.namelist()
        cover = next(n for n in names if "/covers/" in n)
        stego = [n for n in names if "/stego/" in n and n.endswith(Path(cover).name) and n.startswith(cover.split("/")[0])]
        assert len(stego) == 3
        for n in [cover] + stego:
            (tmp / "x.jpg").write_bytes(z.read(n))
            res = dctr_detector.predict_dctr(str(tmp / "x.jpg"), str(tmp / "out" / "jpeg_dctr.npz"))
            assert res["jpeg_quality"] == 75 and res["quality_exact"] and res["color_mode"] == "L"
            assert (res["width"], res["height"]) == (512, 512)
        c = np.array(jpeglib.read_dct(str(_write(tmp / "c.jpg", z.read(cover)))).Y)
        for n in stego:
            s = np.array(jpeglib.read_dct(str(_write(tmp / "s.jpg", z.read(n)))).Y)
            diff = s.astype(int) - c
            assert np.count_nonzero(diff) > 0 and np.abs(diff).max() == 1     # +-1 coefficient changes only
    assert not any(n.startswith("alaska") for n in names)                       # ALASKA test images stay local


def _write(path, data):
    path.write_bytes(data)
    return path


def test_second_run_makes_nothing_again(smoke):
    _, env, ns = smoke
    again = run(env)
    assert again["EXTRACTED"] == 0 and again["NEW_EXTRACTED"] == 0
    assert [g["seconds"] for g in again["GRID"]] == [g["seconds"] for g in ns["GRID"]]
    assert again["BEST"]["C"] == ns["BEST"]["C"] and again["LINES"] == ns["LINES"]


def test_untouched_test_zip_is_refused(smoke, tmp_path):
    _, env, _ = smoke
    bad = dict(env, STEGOSHIELD_NEW_SOURCES=json.dumps({"coco": str(source_zip(tmp_path / "test2017.zip", "jpg"))}))
    with pytest.raises(ValueError, match="untouched test"):
        run(bad)


def test_labelled_stego_zip_and_broken_zip_are_refused(smoke, tmp_path):
    _, env, _ = smoke
    alaska2 = tmp_path / "alaska2-image-steganalysis.zip"
    with zipfile.ZipFile(alaska2, "w") as z:
        for folder in ("Cover", "JMiPOD"):
            buf = io.BytesIO()
            Image.fromarray(gray(5, size=512), "L").save(buf, format="JPEG", quality=75)
            z.writestr(f"{folder}/00001.jpg", buf.getvalue())
    with pytest.raises(ValueError, match="labelled stego dataset"):
        run(dict(env, STEGOSHIELD_NEW_SOURCES=json.dumps({"alaska2": str(alaska2)})))
    cut = tmp_path / "cut.zip"
    cut.write_bytes(alaska2.read_bytes()[:-60])        # index missing, like an interrupted download
    with pytest.raises(ValueError, match="not a complete zip"):
        run(dict(env, STEGOSHIELD_NEW_SOURCES=json.dumps({"cut": str(cut)})))
