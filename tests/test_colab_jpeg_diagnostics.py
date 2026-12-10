"""
StegoShield_Colab_JPEG_diagnostics.ipynb (tools/build_colab_jpeg_diagnostics.py): file is
current, embeds the service sources verbatim, and runs end to end on a tiny dataset.
"""

import json
import os
from pathlib import Path

from tests.test_colab_jpeg_notebook import make_root
from tools import build_colab_jpeg_diagnostics as builder
from tools import package_jpeg_dataset as pack

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_notebook_is_current_and_embeds_sources():
    built = builder.build()
    on_disk = json.loads((PROJECT_ROOT / "StegoShield_Colab_JPEG_diagnostics.ipynb").read_text(encoding="utf-8"))
    assert built == on_disk, "regenerate with python tools/build_colab_jpeg_diagnostics.py"
    code = ["".join(c["source"]) for c in built["cells"] if c["cell_type"] == "code"]
    for src in code:
        compile(src, "cell", "exec")
    embedded = next(s for s in code if s.startswith("SOURCES = "))
    sources = json.loads(embedded[len("SOURCES = "):embedded.index("\n\nSRC = ")])
    for rel in builder.EMBEDDED:
        assert sources[rel] == (PROJECT_ROOT / rel).read_text(encoding="utf-8")


def test_smoke_run_prints_a_summary(tmp_path, capsys):
    root = make_root(tmp_path / "alaska", n=16)
    zip_path = tmp_path / "alaska_jpeg_stego.zip"
    pack.main(["--root", str(root), "--zip", str(zip_path), "--workers", "1"])
    env = {"STEGOSHIELD_SMOKE": "1", "STEGOSHIELD_JPEG_ZIP": str(zip_path), "STEGOSHIELD_JPEG_WORK": str(tmp_path / "w")}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        ns = {"__name__": "__main__"}
        for cell in builder.build()["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), "cell", "exec"), ns)
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    assert len(ns["OVERFIT"]) == 4 and set(ns["DCTR_AUC"]) == {"JUNIWARD", "UERD", "nsF5"}
    out = capsys.readouterr().out
    assert "SUMMARY" in out and "->" in out
