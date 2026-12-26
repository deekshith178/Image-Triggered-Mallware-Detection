"""
StegoShield_Colab_JPEG_CNN_alaska2.ipynb + tools/install_jpeg_cnn.py + the service, end to end on a
tiny ALASKA2-shaped zip (CPU, untrained network): the notebook trains, fits per-quality lines,
tests once, checks clean photos from another source and exports a checkpoint; a second run
resumes and retrains nothing; the installer verifies the reference scores and writes the JPEG CNN
rule into the policy; the service then decides an in-scope colour JPEG with that rule and leaves
an out-of-scope one UNCERTAIN.
"""

import io
import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from app.ensemble import decision_policy as dp
from app.ensemble import fusion
from app.ensemble.fusion import EnsembleDetector
from app.jpeg_dl import cnn_detector as cnn
from tests.test_colab_jpeg_dctr_alaska2_notebook import FOLDERS, kaggle_zip, make_src
from tests.test_colab_jpeg_notebook import gray
from tools import build_colab_jpeg_cnn_alaska2_notebook as builder
from tools import install_jpeg_cnn as installer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_notebook_is_current_and_embeds_sources():
    built = builder.build()
    path = PROJECT_ROOT / "StegoShield_Colab_JPEG_CNN_alaska2.ipynb"
    assert built == json.loads(path.read_text(encoding="utf-8")), \
        "regenerate with python tools/build_colab_jpeg_cnn_alaska2_notebook.py"
    code = ["".join(c["source"]) for c in built["cells"] if c["cell_type"] == "code"]
    for src in code:
        compile(src, "cell", "exec")
    embedded = next(s for s in code if s.startswith("SOURCES = "))
    sources = json.loads(embedded[len("SOURCES = "):embedded.index("\n\nSRC = ")])
    for rel in builder.EMBEDDED:
        assert sources[rel] == (PROJECT_ROOT / rel).read_text(encoding="utf-8")
    assert built["metadata"]["accelerator"] == "GPU"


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


def clean_photo_zip(path, n=8):
    with zipfile.ZipFile(path, "w") as z:
        for i in range(n):
            g = gray(500 + i, size=640)[:480]
            rgb = np.stack([g, np.roll(g, 5, 1), np.roll(g, 11, 0)], -1)
            buf = io.BytesIO()
            Image.fromarray(rgb, "RGB").save(buf, format="PNG")
            z.writestr(f"val2017/{i:012d}.png", buf.getvalue())
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cnn")
    src = make_src(tmp / "src")
    zpath = kaggle_zip(src, tmp / "alaska2-image-steganalysis.zip", prefix="alaska2-image-steganalysis/")
    indep = tmp / "independent_clean"
    indep.mkdir()
    clean_photo_zip(indep / "val2017.zip")
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_PRETRAINED": "0", "STEGOSHIELD_ALASKA2_ZIP": str(zpath),
           "STEGOSHIELD_INDEP_DIR": str(indep), "STEGOSHIELD_CNN_OUT": str(tmp / "out"),
           "STEGOSHIELD_CNN_WORK": str(tmp / "w")}
    torch.manual_seed(0)
    return tmp, env, zpath, run(env)


def test_training_lines_test_and_export(trained):
    tmp, env, zpath, ns = trained
    assert ns["QUALITIES"] == [75, 90, 95] and len(ns["history"]) == 2 and ns["BEST_EPOCH"] in (1, 2)
    for q in (75, 90, 95):
        L = ns["LINES"][q]
        assert 0 <= L["clean_line"] <= L["stego_line"] <= 1 and L["n_independent_cal"] > 0
        r = ns["RESULTS"][q]
        assert set(r["by_method"]) == {"JMiPOD", "JUNIWARD", "UERD"} and r["independent_check"]["n"] > 0
        assert r["may_flag"] in (True, False) and set(r["gate"]) == {"alaska2_test_ok", "independent_check_ok", "rule"}
    assert ns["INDEP_FACTS"]["val2017"]["cal"] == 4 and ns["INDEP_FACTS"]["val2017"]["check"] == 4
    ckpt = tmp / "out" / "jpeg_cnn.pt"
    model = cnn.load_model(ckpt)
    assert model.qualities == [75, 90, 95] and len(model.reference) == 3 * 4 * 2
    assert json.loads((tmp / "out" / "jpeg_cnn_alaska2_results.json").read_text())["sha256"] == model.sha256
    # the service scores an ALASKA2-format file with the right group and threshold
    with zipfile.ZipFile(zpath) as z:
        name = next(r["member"] for r in ns["ROWS"] if r["quality"] == 90 and r["method"] == "UERD")
        res = cnn.predict_jpeg_cnn(z.read(name), str(ckpt))
    assert res["jpeg_quality"] == 90 and res["parameter_group"] == "90" and res["notes"] == []
    assert res["threshold"] == round(model.by_quality["90"]["threshold"], 4)


def test_second_run_resumes_without_training(trained):
    tmp, env, zpath, ns = trained
    again = run(env)
    assert len(again["history"]) == 2 and again["history"] == ns["history"]
    assert again["ROWS"] == ns["ROWS"] and again["LINES"] == ns["LINES"]


def test_installer_verifies_and_writes_the_rule(trained, tmp_path):
    tmp, env, zpath, ns = trained
    models = tmp_path / "models"
    models.mkdir()
    shutil.copyfile(PROJECT_ROOT / "models" / "decision_policy.json", models / "decision_policy.json")
    assert installer.main([str(tmp / "out" / "jpeg_cnn.pt"), "--models_dir", str(models)]) == 0
    policy, problem = dp.load_policy(str(models / "decision_policy.json"))
    assert problem is None and policy.name.startswith("abstain-v5")
    rule = next(r for r in policy.jpeg_rules if r["detector"] == "cnn")
    assert rule["model_sha256"] == cnn._sha256(models / "jpeg_cnn.pt")
    assert rule["scope"] == {"mode": "RGB", "quality": [75, 90, 95], "width": 512, "height": 512, "sampling": "1x1/1x1/1x1"}
    flags = [q for q in (75, 90, 95) if ns["RESULTS"][q]["may_flag"]]
    assert rule["stego_qualities"] == flags and rule["decides_stego"] == bool(flags)
    # Installing a colour CNN must preserve the shipped display-only DCTR policy.
    original, problem = dp.load_policy(str(PROJECT_ROOT / "models" / "decision_policy.json"))
    assert problem is None
    assert policy.jpeg_stego_threshold == original.jpeg_stego_threshold
    assert policy.jpeg_clean_threshold == original.jpeg_clean_threshold
    assert policy.jpeg_decides_stego == original.jpeg_decides_stego
    assert (models / "decision_policy.before_jpeg_cnn.json").is_file()
    # installing again replaces the rule instead of adding a second one
    assert installer.main([str(models / "jpeg_cnn.pt"), "--models_dir", str(models), "--no_stego"]) == 0
    policy, _ = dp.load_policy(str(models / "decision_policy.json"))
    assert [r["name"] for r in policy.jpeg_rules] == [installer.RULE_NAME]
    assert policy.jpeg_rules[0]["stego_qualities"] == [] and policy.name.count("JPEG CNN") == 1


def test_installer_refuses_a_decoder_mismatch(trained, tmp_path):
    tmp, _, _, _ = trained
    ckpt = torch.load(tmp / "out" / "jpeg_cnn.pt", weights_only=True)
    ckpt["reference"][0]["score"] = 1.0 - ckpt["reference"][0]["score"]       # as if Colab saw other pixels
    bad = tmp_path / "bad.pt"
    torch.save(ckpt, bad)
    with pytest.raises(SystemExit, match="reference scores differ"):
        installer.main([str(bad), "--dry_run"])


def test_service_decides_with_the_installed_rule(trained, tmp_path, monkeypatch):
    tmp, _, zpath, ns = trained
    monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    models = tmp_path / "models"
    models.mkdir()
    shutil.copyfile(PROJECT_ROOT / "models" / "decision_policy.json", models / "decision_policy.json")
    installer.main([str(tmp / "out" / "jpeg_cnn.pt"), "--models_dir", str(models)])
    policy, _ = dp.load_policy(str(models / "decision_policy.json"))
    det = EnsembleDetector(jpeg_cnn_model_path=str(models / "jpeg_cnn.pt"), decision_policy=policy)
    with zipfile.ZipFile(zpath) as z:
        member = next(r["member"] for r in ns["ROWS"] if r["quality"] == 75 and r["method"] == "cover")
        data = z.read(member)
    path = tmp_path / "in_scope.jpg"
    path.write_bytes(data)
    out = det.analyze(str(path), "cnn_in_scope")
    d = out["decision"]
    assert d["jpeg_rule"]["applied"] and d["jpeg_rule"]["detector"] == "cnn" and d["jpeg_rule"]["quality"] == 75
    assert d["score"] == out["report_only_models"]["jpeg_cnn"]["score"]
    lines = policy.jpeg_rules[0]["by_quality"]["75"]
    expected = ("STEGO_DETECTED" if d["score"] >= lines["stego"] and 75 in policy.jpeg_rules[0]["stego_qualities"]
                else "CLEAN" if d["score"] < lines["clean"] else "UNCERTAIN")
    assert out["verdict"] == expected
    # 4:2:0 chroma (the usual camera / web format) is outside the validated scope
    sub = tmp_path / "subsampled.jpg"
    Image.open(path).save(sub, format="JPEG", quality=75, subsampling=2)
    out = det.analyze(str(sub), "cnn_420")
    assert out["verdict"] == "UNCERTAIN" and any("chroma sampling" in p for p in out["decision"]["jpeg_rule"]["problems"])


def test_make_rule_respects_the_gate():
    class M:
        by_quality = {"75": {"stego_line": 0.9, "clean_line": 0.2, "threshold": 0.5, "may_flag": True},
                      "90": {"stego_line": 0.95, "clean_line": 0.1, "threshold": 0.5, "may_flag": False}}
        meta = {}
    rule = installer.make_rule(M(), "a" * 64, no_stego=False)
    assert rule["stego_qualities"] == [75] and rule["decides_stego"] and "pre-set check" in rule["why_no_stego"]
    dp.DecisionPolicy(jpeg_rules=[rule])                                    # valid policy entry
    off = installer.make_rule(M(), "a" * 64, no_stego=True)
    assert off["stego_qualities"] == [] and not off["decides_stego"]


def test_policy_cnn_rule_per_quality_flagging():
    rule = {"name": "cnn", "detector": "cnn", "model_sha256": "b" * 64,
            "scope": {"mode": "RGB", "quality": [75, 90], "width": 512, "height": 512, "sampling": "1x1/1x1/1x1"},
            "by_quality": {"75": {"stego": 0.9, "clean": 0.2}, "90": {"stego": 0.8, "clean": 0.3}},
            "decides_stego": True, "stego_qualities": [75], "why_no_stego": "not validated for this quality"}
    policy = dp.DecisionPolicy(name="v5", jpeg_rules=[rule])
    ev = lambda q, s, **kw: dict({"score": s, "model_sha256": "b" * 64, "quality": q, "quality_exact": True,
                                  "mode": "RGB", "width": 512, "height": 512, "sampling": "1x1/1x1/1x1"}, **kw)
    run_ = lambda e: dp.decide(policy, confidence=0.3, branch_scores={"classical": 0.0, "spatial_dl": 0.1, "jpeg_dl": None},
                               payload={"applicable": False}, is_jpeg=True, image_size={"height": 512, "width": 512},
                               jpeg_cnn=e)
    assert run_(ev(75, 0.95))["verdict"] == dp.STEGO and run_(ev(75, 0.95))["rule"] == "jpeg_cnn"
    high90 = run_(ev(90, 0.95))
    assert high90["verdict"] == dp.UNCERTAIN and high90["uncertainty_reasons"] == [dp.BAND_ONLY_EVIDENCE]
    assert "not validated for this quality" in high90["reasons"][0]["message"]
    assert run_(ev(90, 0.25))["verdict"] == dp.CLEAN and run_(ev(90, 0.5))["verdict"] == dp.UNCERTAIN
    assert run_(ev(75, 0.85))["thresholds"] == {"stego_detected": 0.9, "clean_below": 0.2,
                                                "source": "validation split (see jpeg_validation)"}
    for bad, text in ((ev(80, 0.1), "quality 80"), (ev(75, 0.1, sampling="2x2/1x1/1x1"), "chroma sampling"),
                      (ev(75, 0.1, mode="L"), "colour mode"), (ev(75, 0.1, model_sha256="c" * 64), "not the one"),
                      (None, "no JPEG CNN score")):
        d = run_(bad)
        assert d["verdict"] == dp.UNCERTAIN and any(text in p for p in d["jpeg_rule"]["problems"])
    with pytest.raises(ValueError, match="stego_qualities"):
        dp.DecisionPolicy(jpeg_rules=[dict(rule, stego_qualities=[95])])
    with pytest.raises(ValueError, match="detector"):
        dp.DecisionPolicy(jpeg_rules=[dict(rule, detector="other")])


# --- Kaggle: inputs found under /kaggle/input, folders instead of zips -----------------------

def kaggle_input(root: Path, src: Path):
    """A /kaggle/input-like tree: the competition folders, a grayscale splits.csv, COCO and DIV2K."""
    comp = root / "alaska2-image-steganalysis"
    shutil.copytree(src, comp)
    (comp / "Test").mkdir()
    (comp / "Test" / "00001.jpg").write_bytes((src / "Cover" / "00001.jpg").read_bytes())
    (comp / "sample_submission.csv").write_text("Id,Label\n")
    gray_dir = root / "stegoshield-gray-splits"
    gray_dir.mkdir()
    (gray_dir / "splits.csv").write_text(
        "rel_path,label,method,cover,group,split\n"
        "covers/00001.jpg,0,cover,00001,gA,test\ncovers/00002.jpg,0,cover,00002,gB,val\n")
    for folder, base in ((root / "coco-2017" / "val2017", 700), (root / "coco-2017" / "train2017", 800),
                         (root / "div2k" / "DIV2K_valid_HR", 900)):
        folder.mkdir(parents=True)
        for i in range(6):
            g = gray(base + i, size=600)[:520]
            Image.fromarray(np.stack([g, np.roll(g, 3, 1), np.roll(g, 9, 0)], -1), "RGB").save(folder / f"{i:04d}.png")
    return root


@pytest.fixture(scope="module")
def kaggle_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kaggle")
    src = make_src(tmp / "src")
    inp = kaggle_input(tmp / "input", src)
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_PRETRAINED": "0", "STEGOSHIELD_WORKERS": "0",
           "STEGOSHIELD_KAGGLE_INPUT": str(inp), "STEGOSHIELD_CNN_OUT": str(tmp / "working" / "jpeg_cnn_alaska2"),
           "STEGOSHIELD_CNN_WORK": str(tmp / "kwork")}
    torch.manual_seed(0)
    return tmp, inp, env, run(env)


def test_kaggle_mode_finds_inputs_and_exports(kaggle_run, tmp_path):
    tmp, inp, env, ns = kaggle_run
    assert ns["IN_KAGGLE"] and not ns["IN_COLAB"] and not ns["STORE"].is_zip
    assert Path(ns["ALASKA2_ORIGIN"]) == inp / "alaska2-image-steganalysis" and ns["ALASKA2_PREFIX"] == ""
    assert Path(ns["GRAY_SPLITS"]) == inp / "stegoshield-gray-splits" / "splits.csv"
    assert ns["SPLIT_FACTS"]["inherited_from_grayscale"] == 2
    split = {r["cover"]: r["split"] for r in ns["ROWS"]}
    assert split.get("00001") in (None, "test") and split.get("00002") in (None, "val")
    assert set(ns["INDEP_FACTS"]) == {"val2017", "DIV2K_valid_HR"}                 # train2017 is not a clean-check source
    assert not any("Test/" in r["member"] for r in ns["ROWS"])
    out = Path(env["STEGOSHIELD_CNN_OUT"])
    model = cnn.load_model(out / "jpeg_cnn.pt")
    assert model.qualities == [75, 90, 95]
    models = tmp_path / "models"
    models.mkdir()
    shutil.copyfile(PROJECT_ROOT / "models" / "decision_policy.json", models / "decision_policy.json")
    assert installer.main([str(out / "jpeg_cnn.pt"), "--models_dir", str(models)]) == 0


def test_kaggle_resumes_from_an_attached_earlier_output(kaggle_run, tmp_path):
    tmp, inp, env, ns = kaggle_run
    shutil.copytree(Path(env["STEGOSHIELD_CNN_OUT"]), inp / "my-earlier-run" / "jpeg_cnn_alaska2")
    try:
        again = run(dict(env, STEGOSHIELD_CNN_OUT=str(tmp_path / "working" / "jpeg_cnn_alaska2")))
        assert Path(again["PREV_OUT"]) == inp / "my-earlier-run" / "jpeg_cnn_alaska2"
        assert again["history"] == ns["history"] and again["ROWS"] == ns["ROWS"]   # nothing retrained
    finally:
        shutil.rmtree(inp / "my-earlier-run")


def test_kaggle_without_alaska2_says_how_to_add_it(tmp_path):
    (tmp_path / "input" / "something-else").mkdir(parents=True)
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_KAGGLE_INPUT": str(tmp_path / "input"),
           "STEGOSHIELD_CNN_OUT": str(tmp_path / "out"), "STEGOSHIELD_CNN_WORK": str(tmp_path / "w")}
    with pytest.raises(FileNotFoundError, match="Add Input"):
        run(env)
