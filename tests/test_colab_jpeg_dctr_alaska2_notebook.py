"""
tools/package_alaska2.py and StegoShield_Colab_JPEG_DCTR_alaska2.ipynb on a tiny ALASKA2-shaped
tree (colour JPEGs at quality 75 / 90 / 95; Cover, JMiPOD, JUNIWARD, UERD with the same names).
The packager checks names, quality, pairs and splits; the notebook runs end to end, exports a
per-quality model with per-quality thresholds that the service's loader and predict_dctr accept,
and a second run makes nothing again.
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
from tests.test_colab_jpeg_notebook import gray
from tools import build_colab_jpeg_dctr_alaska2_notebook as builder
from app.jpeg_dl import alaska2_split as a2s
from tools import package_alaska2 as pack

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("Cover", "JMiPOD", "JUNIWARD", "UERD")


def make_src(root: Path, per_quality=14, damage=None):
    """A tiny ALASKA2-like tree. Stego = the cover with +-1 on some Y AC coefficients."""
    n = 0
    for q in (75, 90, 95):
        for k in range(per_quality):
            n += 1
            cid = f"{n:05d}"
            g = gray(200 + n, size=512)
            rgb = np.stack([g, np.roll(g, 9, 1), np.roll(g, 17, 0)], -1)
            for d in FOLDERS:
                (root / d).mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb, "RGB").save(root / "Cover" / f"{cid}.jpg", format="JPEG", quality=q, subsampling=0)
            for m, seed in zip(FOLDERS[1:], (1, 2, 3)):
                j = jpeglib.read_dct(str(root / "Cover" / f"{cid}.jpg"))
                y = np.array(j.Y)
                rng = np.random.default_rng(seed * 1000 + n)
                mask = (rng.random(y.shape) < 0.05) & (y != 0)
                mask[..., 0, 0] = False
                y = y + mask * rng.choice([-1, 1], y.shape)
                j.Y = y.astype(j.Y.dtype)
                j.write_dct(str(root / m / f"{cid}.jpg"))
    if damage == "missing":
        (root / "UERD" / "00003.jpg").unlink()
    return root


@pytest.fixture(scope="module")
def packaged(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("a2")
    src = make_src(tmp / "src")
    out = tmp / "pack"
    pack.main(["--src", str(src), "--gray_splits", str(tmp / "none.csv"), "--out", str(out), "--workers", "1",
               "--train_per_qf", "99", "--val_per_qf", "99", "--test_per_qf", "99"])
    return tmp, src, out


def test_packager_outputs_and_split_rules(packaged):
    _, src, out = packaged
    summary = json.loads((out / "summary.json").read_text())
    assert summary["covers"] == 42 and summary["usable_covers"] == 42 and summary["selected_covers"] == 42
    assert summary["quality_counts"] == {"75": 14, "90": 14, "95": 14} and summary["stego_check_problem_covers"] == []
    rows = list(csv.DictReader(open(out / "splits.csv", newline="")))
    assert len(rows) == 42 * 4 and {r["method"] for r in rows} == {"cover", "JMiPOD", "JUNIWARD", "UERD"}
    split_of = {}
    for r in rows:
        assert split_of.setdefault(r["group"], r["split"]) == r["split"]            # a group never spans splits
    for q in ("75", "90", "95"):                                                     # every quality has every split
        assert {r["split"] for r in rows if r["quality"] == q} == {"train", "val", "test"}
    with zipfile.ZipFile(out / "alaska2_subset.zip") as z:
        names = z.namelist()
        assert "alaska2/splits.csv" in names and len(names) == 42 * 4 + 1
        assert all(n.startswith("alaska2/") for n in names)


def test_packager_inherits_the_grayscale_split_and_merges_near_duplicates(tmp_path):
    src = make_src(tmp_path / "src", per_quality=4)
    gray_csv = tmp_path / "gray.csv"
    with open(gray_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "label", "method", "cover", "group", "split"])
        w.writeheader()
        w.writerow({"rel_path": "covers/00001.jpg", "label": 0, "method": "cover", "cover": "00001", "group": "g1", "split": "test"})
        w.writerow({"rel_path": "covers/00002.jpg", "label": 0, "method": "cover", "cover": "00002", "group": "g2", "split": "val"})
    # a near-duplicate of cover 00003 (same picture, other number): it must share 00003's group
    Image.open(src / "Cover" / "00003.jpg").save(src / "Cover" / "00004.jpg", format="JPEG", quality=75, subsampling=0)
    for m in FOLDERS[1:]:
        (src / m / "00004.jpg").write_bytes((src / m / "00003.jpg").read_bytes())
    out = tmp_path / "pack"
    pack.main(["--src", str(src), "--gray_splits", str(gray_csv), "--out", str(out), "--workers", "1", "--no_zip"])
    allrows = {r["cover"]: r for r in csv.DictReader(open(out / "splits_all.csv", newline=""))}
    assert allrows["00001"]["split"] == "test" and allrows["00001"]["inherited"] == "True"
    assert allrows["00002"]["split"] == "val"
    assert allrows["00003"]["group"] == allrows["00004"]["group"] and allrows["00003"]["split"] == allrows["00004"]["split"]


def test_packager_refuses_mismatched_names(tmp_path):
    src = make_src(tmp_path / "src", per_quality=2, damage="missing")
    with pytest.raises(SystemExit, match="UERD"):
        pack.main(["--src", str(src), "--out", str(tmp_path / "pack"), "--workers", "1"])


def test_stego_check_flags_an_identical_copy(tmp_path):
    src = make_src(tmp_path / "src", per_quality=1)
    (src / "JUNIWARD" / "00001.jpg").write_bytes((src / "Cover" / "00001.jpg").read_bytes())
    recs = {r["method"]: r["status"] for r in pack.check_stego((str(src), "00001"))}
    assert recs == {"JMiPOD": "ok", "JUNIWARD": "identical_to_cover", "UERD": "ok"}


# --- notebook ----------------------------------------------------------------------------------

def test_notebook_is_current_and_embeds_sources():
    built = builder.build()
    path = PROJECT_ROOT / "StegoShield_Colab_JPEG_DCTR_alaska2.ipynb"
    assert built == json.loads(path.read_text(encoding="utf-8")), \
        "regenerate with python tools/build_colab_jpeg_dctr_alaska2_notebook.py"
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


def kaggle_zip(src: Path, dest: Path, prefix=""):
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as z:
        for d in FOLDERS:
            for f in sorted((src / d).iterdir()):
                z.write(f, f"{prefix}{d}/{f.name}")
        z.writestr(f"{prefix}Test/00001.jpg", (src / "Cover" / "00001.jpg").read_bytes())    # unused folder
        z.writestr(f"{prefix}sample_submission.csv", "Id,Label\n")
    return dest


def gray_zip(dest, entries):
    """A grayscale-ALASKA-style zip holding only alaska_jpeg/splits.csv."""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["rel_path", "label", "method", "cover", "group", "split"])
    w.writeheader()
    for cid, group, split in entries:
        w.writerow({"rel_path": f"covers/{cid}.jpg", "label": 0, "method": "cover", "cover": cid, "group": group, "split": split})
    with zipfile.ZipFile(dest, "w") as z:
        z.writestr("alaska_jpeg/splits.csv", buf.getvalue())
    return dest


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nb")
    src = make_src(tmp / "src")
    zpath = kaggle_zip(src, tmp / "alaska2-image-steganalysis.zip", prefix="alaska2-image-steganalysis/")
    gz = gray_zip(tmp / "alaska_jpeg_stego.zip", [("00001", "gA", "test"), ("00002", "gB", "val"), ("00020", "gC", "test")])
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_ALASKA2_ZIP": str(zpath), "STEGOSHIELD_JPEG_ZIP": str(gz),
           "STEGOSHIELD_ALASKA2_OUT": str(tmp / "nb_out"), "STEGOSHIELD_ALASKA2_WORK": str(tmp / "w")}
    return tmp, env, zpath, run(env)


def test_notebook_builds_its_subset_from_the_kaggle_zip(smoke):
    tmp, env, zpath, ns = smoke
    rows = ns["ROWS"]
    assert ns["PREFIX"] == "alaska2-image-steganalysis" and ns["QUALITIES"] == [75, 90, 95]
    assert {r["method"] for r in rows} == {"cover", "JMiPOD", "JUNIWARD", "UERD"}
    per_cover = {}
    for r in rows:
        per_cover.setdefault(r["cover"], set()).add(r["method"])
    assert all(len(m) == 4 for m in per_cover.values())                 # every cover with all three stego versions
    split = {r["cover"]: r["split"] for r in rows}
    assert split.get("00001") in (None, "test") and split.get("00002") in (None, "val")   # inherited from the grayscale zip
    assert not any("Test/" in r["rel_path"] for r in rows)
    for q in (75, 90, 95):                                              # every quality has all three splits
        assert {r["split"] for r in rows if r["quality"] == q} == {"train", "val", "test"}
    facts = json.loads((tmp / "nb_out" / "subset_meta.json").read_text())
    assert facts["grayscale_zip_used"] is True and facts["inherited_from_grayscale"] == 3


def test_smoke_run_exports_a_per_quality_model(smoke):
    tmp, env, zpath, ns = smoke
    assert ns["EXTRACTED"] > 0
    model = dctr_detector.load_model(str(tmp / "nb_out" / "jpeg_dctr_alaska2.npz"))
    assert model.mode == "per_qf" and model.meta["qualities"] == [75, 90, 95] and set(model.thresholds) == {"75", "90", "95"}
    report = json.loads((tmp / "nb_out" / "jpeg_dctr_alaska2_results.json").read_text())
    assert set(report["test"]) == {"75", "90", "95"} and report["model_sha256"] == model.sha256
    for q in report["test"].values():
        assert set(q["per_method"]) == {"JMiPOD", "JUNIWARD", "UERD"}
    # the service scores a real colour file with the right group, threshold and no scope note
    for q in (75, 90, 95):
        name = next(r["rel_path"] for r in ns["ROWS"] if r["quality"] == q and r["method"] == "JMiPOD")
        with zipfile.ZipFile(zpath) as z:
            (tmp / "x.jpg").write_bytes(z.read(name))
        res = dctr_detector.predict_dctr(str(tmp / "x.jpg"), str(tmp / "nb_out" / "jpeg_dctr_alaska2.npz"))
        assert res["jpeg_quality"] == q and res["quality_in_training_range"] and res["parameter_group"] == str(q)
        assert res["threshold"] == round(model.thresholds[str(q)], 4) and res["color_mode"] == "RGB" and res["notes"] == []


def test_second_run_reuses_the_subset_features_and_fits(smoke):
    tmp, env, zpath, ns = smoke
    again = run(env)
    assert again["EXTRACTED"] == 0 and again["ROWS"] == ns["ROWS"]
    assert {q: [g["seconds"] for g in again["GRIDS"][q]] for q in again["GRIDS"]} == \
        {q: [g["seconds"] for g in ns["GRIDS"][q]] for q in ns["GRIDS"]}


def test_incomplete_or_wrong_zips_are_refused(smoke, tmp_path):
    tmp, env, zpath, _ = smoke
    cut = tmp_path / "cut.zip"
    cut.write_bytes(zpath.read_bytes()[:-60])                            # index missing: an interrupted download
    with pytest.raises(zipfile.BadZipFile):
        run(dict(env, STEGOSHIELD_ALASKA2_ZIP=str(cut), STEGOSHIELD_ALASKA2_OUT=str(tmp_path / "o1")))
    two = tmp_path / "two.zip"
    with zipfile.ZipFile(zpath) as zin, zipfile.ZipFile(two, "w") as zout:
        for n in zin.namelist():
            if "/UERD/" not in n:
                zout.writestr(n, zin.read(n))
    with pytest.raises(ValueError, match="has no folder"):
        run(dict(env, STEGOSHIELD_ALASKA2_ZIP=str(two), STEGOSHIELD_ALASKA2_OUT=str(tmp_path / "o2")))
    short = tmp_path / "short.zip"
    with zipfile.ZipFile(zpath) as zin, zipfile.ZipFile(short, "w") as zout:
        for n in zin.namelist():
            if not n.endswith("/JMiPOD/00003.jpg"):
                zout.writestr(n, zin.read(n))
    with pytest.raises(ValueError, match="file names differ"):
        run(dict(env, STEGOSHIELD_ALASKA2_ZIP=str(short), STEGOSHIELD_ALASKA2_OUT=str(tmp_path / "o3")))


# --- shared split module ---------------------------------------------------------------------

def test_assign_splits_inherits_and_protects_the_most_guarded_split():
    ids = ["a", "b", "c", "d", "e", "f"]
    quality = {c: 75 for c in ids}
    root = {"a": "a", "b": "a", "c": "c", "d": "d", "e": "e", "f": "f"}          # a and b are one photo group
    split, inherited, conflicts = a2s.assign_splits(ids, quality, root, {"a": "train", "b": "test", "c": "val"}, seed=1)
    assert split["a"] == "test" and conflicts[0]["splits"] == ["test", "train"]    # test beats train
    assert split["c"] == "val" and inherited == {"a", "c"}
    assert {split["d"], split["e"], split["f"]} <= {"train", "val", "test"}
    again, _, _ = a2s.assign_splits(ids, quality, root, {"a": "train", "b": "test", "c": "val"}, seed=1)
    assert again == split                                                         # seeded: reproducible


def test_near_duplicates_are_merged_and_unrelated_photos_are_not():
    base = gray(7, size=512)
    edited = base.copy()
    edited[:16, :16] = np.clip(edited[:16, :16].astype(int) + 20, 0, 255).astype(np.uint8)   # a small local edit
    pics = {"x": base, "y": edited, "z": gray(99, size=512)}
    hashes = {k: a2s.phash64(v) for k, v in pics.items()}
    root, pairs = a2s.near_duplicate_roots(["x", "y", "z"], hashes, lambda k: pics[k])
    assert root["x"] == root["y"] != root["z"] and any(p["confirmed"] for p in pairs)
    a2s.merge_by_label(root, {"x": "g1", "z": "g1"})
    assert root["x"] == root["z"]
