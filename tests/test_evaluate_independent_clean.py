"""
tools/evaluate_independent_clean.py: inventory, rates and intervals, report rendering, and a
small end-to-end run through the real analysis path (every input counts as clean).
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools import evaluate_independent_clean as tool


def photo(seed, h=300, w=280):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    base = 110 + 60 * np.sin(x / 13 + seed) * np.cos(y / 17) + rng.normal(0, 8, (h, w))
    return np.clip(np.stack([base, base * 0.9 + 10, base * 1.05], -1), 0, 255).astype(np.uint8)


def ninja_tree(root: Path):
    for ci, cat in enumerate(("Camera", "Whatsapp")):
        for i in range(2):
            for qf in (70, 90):
                p = root / "Raw" / "Cover" / f"QF{qf}" / cat / f"{100 * ci + i + 1:06d}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(photo(10 * ci + i)).save(p, quality=qf)
    stego = root / "Raw" / "Stego" / "UERD" / "QF70" / "Camera" / "000001.jpg"
    stego.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(photo(0)).save(stego, quality=70)  # must not be picked up as a cover
    return root


def test_ninja_items_lists_covers_only(tmp_path):
    items = tool.ninja_items(ninja_tree(tmp_path / "N"))
    assert len(items) == 8 and all("/Cover/" in i["rel_path"] for i in items)
    assert {i["quality"] for i in items} == {70, 90}
    assert {i["source"] for i in items} == {"Camera/000001", "Camera/000002", "Whatsapp/000101", "Whatsapp/000102"}


def test_folder_items_uses_first_folder_as_category(tmp_path):
    (tmp_path / "png").mkdir()
    Image.fromarray(photo(1)).save(tmp_path / "png" / "a.png")
    Image.fromarray(photo(2)).save(tmp_path / "top.jpg")
    (tmp_path / "notes.txt").write_text("x")
    items = tool.folder_items(tmp_path)
    assert [(i["rel_path"], i["category"]) for i in items] == [("png/a.png", "png"), ("top.jpg", "(top level)")]


def test_rates_wilson_and_cluster_ci():
    rows = [{"verdict": v, "source": s} for v, s in
            [("STEGO_DETECTED", "a"), ("STEGO_DETECTED", "a"), ("CLEAN", "b"), ("UNCERTAIN", "b"),
             ("CLEAN", "c"), ("CLEAN", "c")]]
    r = tool.rates(rows)
    assert (r["stego_detected"], r["uncertain"], r["clean"]) == (2, 1, 3)
    assert r["false_alarm_rate"] == round(2 / 6, 5) and r["false_alarm_rate_among_decided"] == 0.4
    lo, hi = r["false_alarm_ci95"]
    assert lo < 2 / 6 < hi
    ci = tool.cluster_ci(rows, reps=200)
    assert ci[0] >= 0 and ci[1] <= 1 and ci[0] < ci[1]
    assert tool.cluster_ci([{"verdict": "CLEAN", "source": s} for s in "xyz"]) is None  # one image per source
    assert tool.wilson(0, 0) is None and tool.wilson(0, 100)[0] == 0.0


@pytest.mark.parametrize("w, h, band", [(400, 300, "< 0.5 MP"), (1000, 1000, "0.5-2 MP"),
                                        (3000, 2000, "2-8 MP"), (4624, 3468, ">= 8 MP")])
def test_size_band(w, h, band):
    assert tool.size_band({"width": w, "height": h}) == band


def test_end_to_end_ninja_covers_as_png(tmp_path):
    root = ninja_tree(tmp_path / "N")
    out = tmp_path / "out"
    assert tool.main(["--ninja_covers", str(root), "--workers", "1", "--threads", "1", "--out", str(out)]) == 0
    rep = json.loads((out / "summary.json").read_text())
    o = rep["overall"]
    assert o["n"] == 8 and o["errors"] == 0 and o["stego_detected"] + o["uncertain"] + o["clean"] == 8
    assert rep["sources"] == 4 and set(rep["per_quality"]) == {"QF70", "QF90"}
    assert rep["analysis_mode"] == "png" and "no image filtered" in rep["rule"]
    with open(out / "per_image.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and all(r["analysed_as"] == "PNG (decoded pixels)" and len(r["sha256"]) == 64 for r in rows)
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "false alarms" in md and "nothing was filtered" in md


def test_end_to_end_jpeg_mode_is_out_of_scope(tmp_path):
    root = ninja_tree(tmp_path / "N")
    out = tmp_path / "out"
    tool.main(["--ninja_covers", str(root), "--as", "jpeg", "--limit", "2", "--workers", "1", "--threads", "1",
               "--out", str(out)])
    rep = json.loads((out / "summary.json").read_text())
    assert rep["overall"]["uncertain"] == 2                       # JPEG input -> unsupported_input
    assert "unsupported_input" in rep["uncertain_reasons"]


def test_no_images_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no images"):
        tool.main(["--folder", str(tmp_path), "--workers", "1", "--out", str(tmp_path / "o")])
