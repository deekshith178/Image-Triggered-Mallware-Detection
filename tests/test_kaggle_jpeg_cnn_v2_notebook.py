"""
StegoShield_Kaggle_JPEG_CNN_alaska2_v2.ipynb end to end on a tiny ALASKA2-shaped zip (CPU,
untrained network, full-resolution stem, 2 views averaged): the first session starts from a v1
checkpoint and stops at its time limit after one chunk; the next session continues and finishes
(lines, test, gate, export, zip); a third run retrains and rescores nothing. The exported
format-2 checkpoint installs and the service scores with the same views.
"""

import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest
import torch

from app.ensemble import decision_policy as dp
from app.jpeg_dl import cnn_detector as cnn
from tests.test_colab_jpeg_cnn_alaska2_notebook import clean_photo_zip, kaggle_input
from tests.test_colab_jpeg_dctr_alaska2_notebook import kaggle_zip, make_src
from tools import build_kaggle_jpeg_cnn_v2_notebook as builder
from tools import install_jpeg_cnn as installer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_notebook_is_current_and_embeds_sources():
    built = builder.build()
    path = PROJECT_ROOT / "StegoShield_Kaggle_JPEG_CNN_alaska2_v2.ipynb"
    assert built == json.loads(path.read_text(encoding="utf-8")), \
        "regenerate with python tools/build_kaggle_jpeg_cnn_v2_notebook.py"
    code = ["".join(c["source"]) for c in built["cells"] if c["cell_type"] == "code"]
    for src in code:
        compile(src, "cell", "exec")
    embedded = next(s for s in code if s.startswith("SOURCES = "))
    sources = json.loads(embedded[len("SOURCES = "):embedded.index("\n\nSRC = ")])
    for rel in builder.EMBEDDED:
        assert sources[rel] == (PROJECT_ROOT / rel).read_text(encoding="utf-8")
    assert sum(s.startswith("if not TRAINING_DONE:") for s in code) == 5        # cells after training wait for it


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


def v1_checkpoint(path):
    torch.manual_seed(1)
    cnn.save_checkpoint(path, cnn.build_model(pretrained=False), {"by_quality": {}})
    return path


@pytest.fixture(scope="module")
def sessions(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cnn_v2")
    src = make_src(tmp / "src")
    zpath = kaggle_zip(src, tmp / "alaska2-image-steganalysis.zip", prefix="alaska2-image-steganalysis/")
    indep = tmp / "independent_clean"
    indep.mkdir()
    clean_photo_zip(indep / "val2017.zip")
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_PRETRAINED": "0", "STEGOSHIELD_ALASKA2_ZIP": str(zpath),
           "STEGOSHIELD_INDEP_DIR": str(indep), "STEGOSHIELD_CNN_OUT": str(tmp / "out" / "jpeg_cnn_alaska2_v2"),
           "STEGOSHIELD_CNN_WORK": str(tmp / "w"), "STEGOSHIELD_TTA": "2",
           "STEGOSHIELD_CNN_INIT": str(v1_checkpoint(tmp / "v1.pt"))}
    torch.manual_seed(0)
    first = run(dict(env, STEGOSHIELD_SESSION_HOURS="0.0000001"))      # a session that ends after one chunk
    second = run(env)
    return tmp, env, zpath, first, second


def test_first_session_stops_after_saving(sessions):
    tmp, env, zpath, first, second = sessions
    assert first["INIT_FROM"] == Path(env["STEGOSHIELD_CNN_INIT"]) and first["STEM_STRIDE"] == 1
    assert not first["TRAINING_DONE"] and len(first["history"]) == 1 and first["N_CHUNKS"] == 4
    assert "LINES" not in first and "S_INDEP" not in first                 # later cells waited


def test_next_session_continues_and_exports(sessions):
    tmp, env, zpath, first, second = sessions
    assert second["TRAINING_DONE"] and [h["chunk"] for h in second["history"]] == [1, 2, 3, 4]
    assert second["history"][0] == first["history"][0]
    assert second["history"][-1]["images_seen"] == second["TOTAL"] == 2 * 16
    for q in (75, 90, 95):
        L = second["LINES"][q]
        assert 0 <= L["clean_line"] <= L["stego_line"] <= 1
        assert second["RESULTS"][q]["may_flag"] in (True, False)
    out = Path(env["STEGOSHIELD_CNN_OUT"])
    raw = torch.load(out / "jpeg_cnn.pt", weights_only=True)
    assert raw["format"] == 2 and raw["arch"] == "efficientnet_b0" and raw["options"] == {"stem_stride": 1, "tta": 2}
    model = cnn.load_model(out / "jpeg_cnn.pt")
    assert model.stem_stride == 1 and model.tta == 2 and model.net.features[0][0].stride == (1, 1)
    res = json.loads((out / "jpeg_cnn_alaska2_results.json").read_text())
    assert res["sha256"] == model.sha256 and res["options"] == {"stem_stride": 1, "tta": 2}
    assert res["test_attempt"]["number"] == 2 and res["best_chunk"] in (1, 2, 3, 4)
    zips = list(out.parent.glob("jpeg_cnn_alaska2_v2_*.zip"))
    assert zips and "jpeg_cnn.pt" in zipfile.ZipFile(zips[0]).namelist()
    assert not any(n.startswith("scores_") or n == "last.pt" for n in zipfile.ZipFile(zips[0]).namelist())
    # the service scores with the same views as the notebook
    with zipfile.ZipFile(zpath) as z:
        name = next(r["member"] for r in second["ROWS"] if r["quality"] == 90 and r["method"] == "UERD")
        got = cnn.predict_jpeg_cnn(z.read(name), str(out / "jpeg_cnn.pt"))
    assert "full-resolution stem" in got["model"] and "2 views averaged" in got["model"]


def test_third_run_retrains_and_rescores_nothing(sessions, capsys):
    tmp, env, zpath, first, second = sessions
    again = run(env)
    assert again["history"] == second["history"] and again["LINES"] == second["LINES"]
    printed = capsys.readouterr().out
    assert "scores_val reused" in printed and "scores_test reused" in printed and "scores_independent reused" in printed


def test_installer_accepts_the_v2_checkpoint(sessions, tmp_path):
    tmp, env, zpath, first, second = sessions
    models = tmp_path / "models"
    models.mkdir()
    shutil.copyfile(PROJECT_ROOT / "models" / "decision_policy.json", models / "decision_policy.json")
    ckpt = Path(env["STEGOSHIELD_CNN_OUT"]) / "jpeg_cnn.pt"
    assert installer.main([str(ckpt), "--models_dir", str(models)]) == 0
    policy, problem = dp.load_policy(str(models / "decision_policy.json"))
    assert problem is None and next(r for r in policy.jpeg_rules if r["detector"] == "cnn")


def test_kaggle_finds_the_v1_model_and_its_own_output(tmp_path):
    src = make_src(tmp_path / "src")
    inp = kaggle_input(tmp_path / "input", src)
    (inp / "stegoshield-jpeg-cnn-v1").mkdir()
    v1_checkpoint(inp / "stegoshield-jpeg-cnn-v1" / "jpeg_cnn.pt")
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_PRETRAINED": "0", "STEGOSHIELD_WORKERS": "0",
           "STEGOSHIELD_KAGGLE_INPUT": str(inp), "STEGOSHIELD_STEM_STRIDE": "2", "STEGOSHIELD_TTA": "1",
           "STEGOSHIELD_CNN_OUT": str(tmp_path / "working" / "jpeg_cnn_alaska2_v2"),
           "STEGOSHIELD_CNN_WORK": str(tmp_path / "kwork"), "STEGOSHIELD_SESSION_HOURS": "0.0000001"}
    ns = run(env)
    assert ns["INIT_FROM"] == inp / "stegoshield-jpeg-cnn-v1" / "jpeg_cnn.pt" and ns["PREV_OUT"] is None
    assert not ns["TRAINING_DONE"]
    # the next session: this output attached as input is found and continued
    shutil.copytree(tmp_path / "working" / "jpeg_cnn_alaska2_v2", inp / "my-v2-run" / "jpeg_cnn_alaska2_v2")
    nxt = run(dict(env, STEGOSHIELD_CNN_OUT=str(tmp_path / "working2" / "jpeg_cnn_alaska2_v2")))
    assert nxt["PREV_OUT"] == inp / "my-v2-run" / "jpeg_cnn_alaska2_v2"
    assert nxt["history"][0] == ns["history"][0] and len(nxt["history"]) == 2
