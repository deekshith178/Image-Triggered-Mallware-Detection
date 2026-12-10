"""
tools/compare_false_alarm_fixes.py: the blocking measure, each candidate's decision change,
the constraints, and an end-to-end selection on a small synthetic setup.
"""

import csv
import io
import json

import numpy as np
import pytest
from PIL import Image

from app.ensemble import decision_policy as dp
from tools import compare_false_alarm_fixes as tool

POLICY = dp.DecisionPolicy(name="t", stego_threshold=0.4913, clean_threshold=0.4913)


def row(spatial, vote, evidence=0.0, label=0, size=512, blockiness=1.0):
    return {"rel_path": "x.png", "label": label, "family": "clean", "height": size, "width": size,
            "vote": vote, "evidence": evidence, "payload_error": None, "spatial": spatial,
            "spatial_na": None, "resampling_score": 0.0, "blockiness": blockiness}


def smooth(seed=0, n=128):
    y, x = np.mgrid[0:n, 0:n]
    base = 120 + 60 * np.sin(x / 9 + seed) * np.cos(y / 13)
    return np.clip(np.stack([base, base * 0.9, base * 1.1], -1), 0, 255).astype(np.uint8)


def test_blockiness_rises_with_jpeg_blocking_and_needs_16_px():
    img = smooth()
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=10)
    jpeg = np.asarray(Image.open(buf).convert("RGB"))
    assert tool.blockiness(jpeg) > tool.blockiness(img) > 0.9
    assert np.isnan(tool.blockiness(img[:10, :10]))


def test_baseline_band_and_payload():
    assert tool.decide_row(POLICY, row(0.9, 1.0), "baseline") == (dp.STEGO, "score_band")
    assert tool.decide_row(POLICY, row(0.2, 0.0), "baseline") == (dp.CLEAN, "score_band")
    assert tool.decide_row(POLICY, row(0.2, 0.0, evidence=9.0), "baseline")[1] == "payload_override"


def test_c1_turns_only_band_stego_into_uncertain():
    assert tool.decide_row(POLICY, row(0.9, 1.0), "C1") == (dp.UNCERTAIN, "band_only")
    assert tool.decide_row(POLICY, row(0.9, 1.0, evidence=9.0), "C1")[0] == dp.STEGO
    assert tool.decide_row(POLICY, row(0.2, 0.0), "C1")[0] == dp.CLEAN


def test_c2_gates_the_classical_vote():
    r = row(0.3, 1.0)                                   # 0.6 * 0.3 + 0.4 = 0.58 -> STEGO
    assert tool.decide_row(POLICY, r, "baseline")[0] == dp.STEGO
    assert tool.decide_row(POLICY, r, "C2", 0.5)[0] == dp.CLEAN
    assert tool.decide_row(POLICY, row(0.6, 1.0), "C2", 0.5)[0] == dp.STEGO
    assert tool.decide_row(POLICY, row(0.6, 1.0), "C2", "never")[0] == dp.CLEAN


def test_c3_and_c4():
    assert tool.decide_row(POLICY, row(0.2, 0.0, blockiness=3.0), "C3", tau=2.0) == (dp.UNCERTAIN, "jpeg_history")
    assert tool.decide_row(POLICY, row(0.2, 0.0, evidence=9.0, blockiness=3.0), "C3", tau=2.0)[0] == dp.STEGO
    assert tool.decide_row(POLICY, row(0.9, 1.0), "C4", 1.0)[0] == dp.CLEAN
    assert tool.decide_row(POLICY, row(1.0, 1.0), "C4", 1.0)[0] == dp.STEGO
    assert tool.decide_row(POLICY, row(1.0, 1.0), "C4", "never")[0] == dp.CLEAN


def test_constraints():
    rows = [row(0.9, 1.0, label=1) for _ in range(1000)] + [row(0.1, 0.0) for _ in range(10)]
    base = tool.verdicts(POLICY, rows, "baseline")
    c_base = tool.counts(rows, base, base)
    worse = [(dp.CLEAN, "score_band")] * 2 + base[2:]
    assert not tool.meets(tool.counts(rows, worse, base), c_base)       # 2 > 0.1% of 1,000
    one = [(dp.CLEAN, "score_band")] + base[1:]
    assert tool.meets(tool.counts(rows, one, base), c_base)
    false_alarm = base[:-1] + [(dp.STEGO, "score_band")]
    assert not tool.meets(tool.counts(rows, false_alarm, base), c_base)


def _components(directory, name, items):
    """items: (image path, label, spatial, vote, evidence)."""
    with open(directory / f"{name}_classical.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "label", "algorithm", "height", "width", "classical_vote", "payload_evidence", "payload_error"])
        for p, l, _, v, e in items:
            w.writerow([p, l, "clean" if l == 0 else "js", 512, 512, v, e, ""])   # >= the 256 px minimum
    with open(directory / f"{name}_spatial.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "spatial_score", "spatial_not_applicable"])
        for p, _, s, _, _ in items:
            w.writerow([p, s, ""])


def test_select_stage_end_to_end(tmp_path, monkeypatch):
    imgs = tmp_path / "img"
    imgs.mkdir()
    paths = []
    for i in range(6):
        p = imgs / f"{i}.png"
        Image.fromarray(smooth(i)).save(p)
        paths.append(str(p))
    ext, nu, out = tmp_path / "ext", tmp_path / "nu", tmp_path / "out"
    for d in (ext, nu, out):
        d.mkdir()
    # External clean images: two band false alarms driven by SRNet, one by the classical vote.
    clean_items = [(paths[0], 0, 0.95, 0.0, 0.0), (paths[1], 0, 0.9, 0.0, 0.0), (paths[2], 0, 0.3, 1.0, 0.0),
                   (paths[3], 0, 0.1, 0.0, 0.0)]
    _components(ext, "components_ext_fit", clean_items)
    _components(ext, "components_ext_val", clean_items)
    # Project val: stego caught by the payload rule, clean below the band.
    _components(nu, "components_val", [(paths[4], 1, 0.6, 1.0, 9.0), (paths[5], 0, 0.1, 0.0, 0.0)])
    monkeypatch.setattr(tool, "EXT", ext)
    monkeypatch.setattr(tool, "NU", nu)
    monkeypatch.setattr(tool, "OUT", out)
    tool.stage_select(POLICY, workers=1)
    sel = json.loads((out / "selection.json").read_text())
    c = sel["candidates"]
    assert c["baseline"]["val"]["clean"]["STEGO_DETECTED"] == 3
    assert c["C1"]["val"]["clean"]["STEGO_DETECTED"] == 0 and c["C1"]["val"]["clean"]["UNCERTAIN"] == 3
    assert c["C2"]["param"] == 0.4 and c["C2"]["val"]["clean"]["STEGO_DETECTED"] == 2
    assert c["C4"]["val"]["clean"]["STEGO_DETECTED"] == 0
    assert sel["selected"] == "C1"                                   # tie with C4: the pre-set order
    assert (out / "selection.md").read_text(encoding="utf-8").count("Selected") == 1
    assert (out / "pixel_ext_val.csv").is_file()
