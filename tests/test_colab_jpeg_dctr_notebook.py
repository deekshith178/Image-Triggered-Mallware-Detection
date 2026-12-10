"""
StegoShield_Colab_JPEG_DCTR.ipynb (tools/build_colab_jpeg_dctr_notebook.py): the file is
current, embeds the service's DCTR code verbatim, and runs end to end on tiny data, exporting
a model the service's own loader and predict_dctr accept. Resuming reuses saved feature chunks.
"""

import json
import os
from pathlib import Path

from app.jpeg_dl import dctr_detector
from tests.test_colab_jpeg_notebook import gray, jpeg_bytes, make_root
from tools import build_colab_jpeg_dctr_notebook as builder
from tools import package_jpeg_dataset as pack

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_notebook_is_current_and_embeds_sources():
    built = builder.build()
    on_disk = json.loads((PROJECT_ROOT / "StegoShield_Colab_JPEG_DCTR.ipynb").read_text(encoding="utf-8"))
    assert built == on_disk, "regenerate with python tools/build_colab_jpeg_dctr_notebook.py"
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


def test_smoke_run_exports_a_model_the_service_loads(tmp_path):
    root = make_root(tmp_path / "alaska", n=16)
    zip_path = tmp_path / "alaska_jpeg_stego.zip"
    pack.main(["--root", str(root), "--zip", str(zip_path), "--workers", "1"])
    out = tmp_path / "out"
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_JPEG_ZIP": str(zip_path),
           "STEGOSHIELD_JPEG_OUT": str(out), "STEGOSHIELD_JPEG_WORK": str(tmp_path / "w")}
    ns = run(env)
    assert ns["EXTRACTED"] > 0 and ns["BEST"]["C"] in ns["C_GRID"]
    model = dctr_detector.load_model(str(out / "jpeg_dctr.npz"))
    assert model.mode == "global" and model.meta["qualities"] == [75]
    assert model.meta["test_summary"]["n_cover"] > 0 and set(model.meta["test_summary"]["per_method_auc"]) == {"JUNIWARD", "UERD", "nsF5"}
    report = json.loads((out / "jpeg_dctr_alaska_results.json").read_text())
    assert len(report["grid"]) == 6 and report["model_sha256"] == model.sha256
    image = tmp_path / "x.jpg"
    image.write_bytes(jpeg_bytes(gray(77)))
    res = dctr_detector.predict_dctr(str(image), str(out / "jpeg_dctr.npz"))
    assert res["jpeg_quality"] == 75 and res["quality_in_training_range"] and 0 <= res["score"] <= 1
    assert (out / "fits" / "C_0.1.npz").is_file() and all("coef" not in g for g in report["grid"])
    # A second run reuses every saved feature chunk and every saved fit.
    again = run(env)
    assert again["EXTRACTED"] == 0
    assert [g["seconds"] for g in again["GRID"]] == [g["seconds"] for g in ns["GRID"]]
    assert again["BEST"]["C"] == ns["BEST"]["C"] and again["THRESHOLD"] == ns["THRESHOLD"]
