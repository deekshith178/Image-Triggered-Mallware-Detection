"""
tools/train_jpeg_dctr.py: inventory, near-duplicate grouping, source-grouped splits, the
validation threshold rule, metrics, and an end-to-end run on a tiny synthetic NINJA tree.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.jpeg_dl import dctr_detector as det
from tools import train_jpeg_dctr as tool

CATS = ("Camera", "Screenshots")


def scene(seed, size=64):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    f = rng.uniform(0.05, 0.4, 4)
    base = 128 + 60 * np.sin(f[0] * x + f[1] * y) + 40 * np.cos(f[2] * x - f[3] * y) + rng.normal(0, 4, (size, size))
    return np.clip(np.stack([base, base * 0.9, base * 1.1], -1), 0, 255).astype(np.uint8)


def build_ninja(root: Path, per_cat=5, duplicate=False):
    for ci, cat in enumerate(CATS):
        for i in range(per_cat):
            img = scene(100 * ci + i)
            if duplicate and cat == "Screenshots" and i == 1:
                img = scene(100 * 0 + 0)  # same picture as Camera/000001
            for qf in tool.QUALITIES:
                p = root / "Raw" / "Cover" / f"QF{qf}" / cat / f"{i + 1:06d}.jpg"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(p, quality=qf)
                for mi, m in enumerate(tool.METHODS):
                    noisy = np.clip(img.astype(int) + np.random.default_rng(mi + 7 * i).integers(-6, 7, img.shape),
                                    0, 255).astype(np.uint8)
                    s = root / "Raw" / "Stego" / m / f"QF{qf}" / cat / f"{i + 1:06d}.jpg"
                    s.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(noisy).save(s, quality=qf)
    return root


def test_inventory_counts_and_fields(tmp_path):
    items = tool.inventory(build_ninja(tmp_path / "N"))
    assert len(items) == 2 * 5 * 3 * 4
    covers = [r for r in items if r["label"] == 0]
    assert len(covers) == 30 and {r["method"] for r in items} == {"cover", *tool.METHODS}
    assert items[0]["source"].count("/") == 1 and {r["quality"] for r in items} == set(tool.QUALITIES)


def test_inventory_rejects_stego_without_cover(tmp_path):
    root = build_ninja(tmp_path / "N", per_cat=2)
    (root / "Raw" / "Cover" / "QF70" / "Camera" / "000001.jpg").unlink()
    with pytest.raises(SystemExit, match="no cover"):
        tool.inventory(root)


def test_near_duplicate_sources_are_merged_and_kept_in_one_split(tmp_path):
    root = build_ninja(tmp_path / "N", duplicate=True)
    items = tool.inventory(root)
    groups, pairs = tool.near_duplicate_groups(root, items)
    assert groups["Camera/000001"] == groups["Screenshots/000002"]
    assert sum(p["confirmed"] for p in pairs) == 1
    split = tool.make_splits(groups)
    assert split[groups["Camera/000001"]] == split[groups["Screenshots/000002"]]


def test_splits_are_grouped_stratified_and_seeded():
    groups = {f"{c}/{i:06d}": f"{c}/{i:06d}" for c in CATS for i in range(10)}
    a, b = tool.make_splits(groups), tool.make_splits(groups)
    assert a == b
    for c in CATS:
        counts = {s: sum(1 for g, v in a.items() if g.startswith(c) and v == s) for s in ("train", "val", "test")}
        assert counts == {"train": 6, "val": 2, "test": 2}


def test_min_pe_threshold_prefers_higher_on_ties():
    t, pe = tool.min_pe_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert pe == 0.0 and t == 0.8
    t, pe = tool.min_pe_threshold([0, 1], [0.5, 0.5])
    assert pe == 0.5 and t > 0.5


def test_binary_metrics_and_majority_baseline():
    m = tool.binary_metrics([0, 0, 1, 1, 1, 1], [0.1, 0.7, 0.8, 0.9, 0.2, 0.6], 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (3, 1, 1, 1)
    assert m["fpr"] == 0.5 and m["tpr"] == 0.75 and m["p_e"] == 0.375
    assert m["majority_baseline_accuracy"] == round(4 / 6, 5)
    single = tool.binary_metrics([1, 1], [0.9, 0.1], 0.5)
    assert single["auc"] is None and single["fpr"] is None and single["p_e"] is None


def test_cluster_bootstrap_resamples_groups():
    y = [0, 1, 0, 1, 0, 1]
    s = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7]
    ci = tool.cluster_bootstrap(y, s, ["a", "a", "b", "b", "c", "c"], 0.5, reps=50)
    assert ci["auc"] == [1.0, 1.0] and ci["p_e"] == [0.0, 0.0]


def test_end_to_end_on_synthetic_ninja(tmp_path):
    root = build_ninja(tmp_path / "N")
    out, model = tmp_path / "out", tmp_path / "jpeg_dctr.npz"
    assert tool.main(["--ninja", str(root), "--out", str(out), "--model_out", str(model), "--workers", "1"]) == 0
    rep = json.loads((out / "summary.json").read_text())
    assert rep["splits"]["train"]["covers"] == 18 and rep["splits"]["test"]["stego"] == 18
    assert {c["mode"] for c in rep["selection"]["candidates"]} == {"global", "per_qf"}
    assert len(rep["selection"]["candidates"]) == 2 * len(tool.C_GRID)
    assert set(rep["test"]["per_method"]) == set(tool.METHODS)
    assert set(rep["test"]["per_method_quality"]) == {f"{m} QF{q}" for m in tool.METHODS for q in tool.QUALITIES}
    assert "auc" in rep["test"]["overall_ci95"]
    loaded = det.load_model(model)
    assert loaded.threshold == rep["threshold"]["value"] and loaded.meta["test_summary"]["n_cover"] == 6
    splits = json.loads((out / "splits.json").read_text())
    assert len(splits) == 10
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "frozen before the test run" in md and "Per method x quality" in md
    # Cached features are reused on a second run, with identical results.
    assert tool.main(["--ninja", str(root), "--out", str(out), "--model_out", str(model), "--workers", "1"]) == 0
    again = json.loads((out / "summary.json").read_text())
    assert again["test"]["overall"] == rep["test"]["overall"]
