"""
Split-hygiene exclusion list (app/evaluation/exclusions.py) and its use by the evaluation
tools: evaluate.py's pipeline, tools/compare_decision_policies.py and
tools/evaluate_decision_policy.py report all / deleaked / deleaked_bit0_scope /
two_plane_stego side by side.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from app.evaluation import exclusions as ex
from app.evaluation.dataset import StegoEvaluationDataset
from app.evaluation.detectors import BaseDetectorAdapter
from app.evaluation.pipeline import EvaluationPipeline
from tools import audit_split_hygiene as audit_tool
from tools import compare_decision_policies as cmp_tool
from tools import evaluate_decision_policy as fit_tool

LEAKED = "04001"
TWO_PLANE = "ds/test/stego_b64/image_04003_js_0.png"


def write_list(path: Path, leaked=(LEAKED,), two_plane=(TWO_PLANE,), fmt=1) -> Path:
    path.write_text(json.dumps({
        "format": fmt, "audit_run_utc": "2026-10-22T00:00:00Z",
        "leaked_test_covers": [{"cover_id": c, "matches": []} for c in leaked],
        "two_plane_stego": [{"rel_path": p} for p in two_plane]}), encoding="utf-8")
    return path


@pytest.fixture
def exclusions(tmp_path):
    return ex.load_exclusions(write_list(tmp_path / "split_exclusions.json"))


# --- the list ------------------------------------------------------------------------------

@pytest.mark.parametrize("value, expected", [("04001", "4001"), ("4001", "4001"), (4001, "4001"),
                                             ("cov_01", "cov_01"), (" 007 ", "7")])
def test_normalize_cover_id(value, expected):
    assert ex.normalize_cover_id(value) == expected


@pytest.mark.parametrize("path, expected", [
    ("archive (1)/test/test/clean/04001.png", "4001"),
    ("archive (1)\\test\\test\\stego_zip\\image_04001_url_ip_2.png", "4001"),
    ("somewhere/notes.txt", None),
])
def test_cover_id_from_path(path, expected):
    assert ex.cover_id_from_path(path) == expected


def test_tags_and_masks(exclusions):
    paths = ["ds/test/clean/04001.png", "ds/test/stego/image_04001_js_0.png",
             "ds/test/clean/04003.png", TWO_PLANE, "ds/test/stego/image_04003_js_0.png",
             "ds\\test\\stego_b64\\image_04003_js_0.png"]
    labels = [0, 1, 0, 1, 1, 1]
    assert [exclusions.tag(p) for p in paths] == ["leaked_cover", "leaked_cover", "in_scope",
                                                  "two_plane", "in_scope", "two_plane"]
    m = exclusions.masks(paths, labels)
    assert m[ex.ALL].all()
    assert m[ex.DELEAKED].tolist() == [False, False, True, True, True, True]
    assert m[ex.DELEAKED_BIT0].tolist() == [False, False, True, False, True, False]
    assert m[ex.TWO_PLANE].tolist() == [False, False, False, True, False, True]
    # A cover ID from the manifest wins over the file name and may be an int without zeros.
    assert exclusions.is_leaked("whatever.png", 4001)


def test_leaked_two_plane_image_is_still_counted_as_two_plane(tmp_path):
    exc = ex.load_exclusions(write_list(tmp_path / "x.json", leaked=("04003",)))
    m = exc.masks([TWO_PLANE], [1])
    assert not m[ex.DELEAKED][0] and m[ex.TWO_PLANE][0]


def test_missing_default_file_gives_empty_list(monkeypatch, tmp_path):
    monkeypatch.setattr(ex, "DEFAULT_EXCLUSIONS_FILE", tmp_path / "absent.json")
    exc = ex.load_exclusions()
    assert exc.empty and "no exclusion list" in exc.source["note"]
    with pytest.raises(FileNotFoundError):
        ex.load_exclusions(required=True)


def test_explicit_missing_file_and_bad_format_raise(tmp_path):
    with pytest.raises(FileNotFoundError):
        ex.load_exclusions(tmp_path / "absent.json")
    with pytest.raises(ValueError, match="format"):
        ex.load_exclusions(write_list(tmp_path / "v2.json", fmt=2))


def test_describe_has_no_absolute_path(exclusions):
    d = exclusions.describe()
    assert d["leaked_test_covers"] == 1 and d["two_plane_stego"] == 1
    assert not Path(d["file"]).is_absolute()
    assert set(d["subsets"]) == set(ex.SUBSETS)


def test_shipped_list_matches_the_2026_10_22_audit():
    exc = ex.load_exclusions(required=True)
    assert len(exc.leaked_cover_ids) == 20 and len(exc.two_plane_paths) == 151
    assert {"4376", "5485"} <= exc.leaked_cover_ids  # the two pixel-identical covers
    assert all("/test/" in p and ("stego_b64" in p or "stego_zip" in p) for p in exc.two_plane_paths)


# --- building the list from audit results -------------------------------------------------

def _records():
    rec = lambda path, group, label, cid, **kw: dict(rel_path=path, group=group, label=label,  # noqa: E731
                                                     cover_id=cid, pixel_sha256=kw.pop("h", path), **kw)
    return [
        rec("t/test/clean/04001.png", "test", 0, "04001"),
        rec("t/train/clean/00010.png", "train", 0, "00010"),
        rec("t/test/clean/04002.png", "test", 0, "04002", h="same"),
        rec("t/val/clean/06002.png", "val", 0, "06002", h="same"),
        rec("t/train/clean/00011.png", "train", 0, "00011"),
        rec("t/val/clean/06003.png", "val", 0, "06003"),
        rec("t/test/stego_b64/image_04005_js_0.png", "test", 1, "04005",
            pair_status="changes_above_lsb", high_changed=12, manifests="test_b64", family="js"),
        rec("t/test/stego/image_04005_js_0.png", "test", 1, "04005", pair_status="ok"),
    ]


def test_build_exclusions_takes_test_side_of_confirmed_pairs_and_identical_hashes():
    near = {"candidate_max_distance": 6, "min_psnr_db": 30.0, "candidates": [
        {"path_a": "t/test/clean/04001.png", "group_a": "test", "path_b": "t/train/clean/00010.png",
         "group_b": "train", "phash_distance": 2, "psnr_db": 41.0, "confirmed": True},
        {"path_a": "t/train/clean/00011.png", "group_a": "train", "path_b": "t/val/clean/06003.png",
         "group_b": "val", "phash_distance": 0, "psnr_db": 50.0, "confirmed": True},
        {"path_a": "t/test/clean/04002.png", "group_a": "test", "path_b": "t/train/clean/00011.png",
         "group_b": "train", "phash_distance": 5, "psnr_db": 20.0, "confirmed": False},
    ]}
    data = ex.build_exclusions(_records(), near, audit_run_utc="run")
    ids = [c["cover_id"] for c in data["leaked_test_covers"]]
    assert ids == ["04001", "04002"]  # train-val pair not listed; unconfirmed pair not listed
    second = data["leaked_test_covers"][1]["matches"]
    assert second == [{"test_path": "t/test/clean/04002.png", "match_path": "t/val/clean/06002.png",
                       "match_group": "val", "kind": "identical"}]
    assert [s["rel_path"] for s in data["two_plane_stego"]] == ["t/test/stego_b64/image_04005_js_0.png"]
    assert data["format"] == 1 and data["audit_run_utc"] == "run"


def test_audit_tool_writes_and_rebuilds_the_list(tmp_path):
    # Minimal dataset: one test cover duplicated in train, one two-plane stego image.
    rng = np.random.default_rng(0)
    root = tmp_path
    (root / "processed").mkdir()
    rows = {"train": [], "val": [], "test": []}

    def put(split, kind, name, arr, label, cid):
        rel = f"ds/{split}/{kind}/{name}.png"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(root / rel)
        rows[split].append({"rel_path": rel, "label": label, "algorithm": "clean" if not label else "js",
                            "variant": "clean" if not label else "plain", "cover_id": cid})

    a, b, c = (rng.integers(0, 256, (32, 32, 3), dtype=np.uint8) for _ in range(3))
    put("train", "clean", "00001", a, 0, "00001")
    put("val", "clean", "06001", b, 0, "06001")
    put("test", "clean", "04001", a, 0, "04001")
    put("test", "clean", "04002", c, 0, "04002")
    put("test", "stego", "image_04002_js_0", c ^ np.uint8(3), 1, "04002")
    for split, rs in rows.items():
        pd.DataFrame(rs).to_csv(root / "processed" / f"manifest_{split}.csv", index=False)
    out, listed = tmp_path / "out", tmp_path / "split_exclusions.json"
    args = ["--manifest_dir", str(root / "processed"), "--manifests", "train,val,test",
            "--root", str(root), "--workers", "1", "--out", str(out)]
    assert audit_tool.main(args + ["--write_exclusions", str(listed)]) == 1
    first = json.loads(listed.read_text())
    assert [c["cover_id"] for c in first["leaked_test_covers"]] == ["04001"]
    assert [s["rel_path"] for s in first["two_plane_stego"]] == ["ds/test/stego/image_04002_js_0.png"]

    rebuilt = tmp_path / "rebuilt.json"
    assert audit_tool.main(["--exclusions_from", str(out), "--write_exclusions", str(rebuilt)]) == 0
    assert json.loads(rebuilt.read_text()) == first
    with pytest.raises(SystemExit):
        audit_tool.main(["--exclusions_from", str(out)])


# --- evaluate.py pipeline -------------------------------------------------------------------

class PathDetector(BaseDetectorAdapter):
    """Flags stego by file name, except the two-plane image, which it misses."""

    def predict(self, image_path):
        p = str(image_path).replace("\\", "/")
        hit = "/stego" in p and not p.endswith(TWO_PLANE)
        return {"score": 0.9 if hit else 0.1, "prediction": int(hit), "estimated_payload": None,
                "latency_ms": 1.0, "raw": {}}


@pytest.fixture
def test_manifest(tmp_path):
    recs = []
    for cid in ("04001", "04002", "04003"):
        for rel, label in ((f"ds/test/clean/{cid}.png", 0), (f"ds/test/stego/image_{cid}_js_0.png", 1),
                           (f"ds/test/stego_b64/image_{cid}_js_0.png", 1)):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (int(cid[-1]) * 40, 0, label * 99)).save(tmp_path / rel)
            recs.append({"rel_path": rel, "label": label, "algorithm": "clean" if not label else "js",
                         "variant": "clean" if not label else "plain", "payload_bpp": 0.0, "cover_id": cid})
    manifest = tmp_path / "manifest_test.csv"
    pd.DataFrame(recs).to_csv(manifest, index=False)
    return manifest, tmp_path


def test_pipeline_reports_subsets_and_tags_predictions(test_manifest, exclusions, tmp_path):
    manifest, root = test_manifest
    out = tmp_path / "eval"
    pipe = EvaluationPipeline(StegoEvaluationDataset(manifest, project_root=root),
                              [PathDetector("det")], output_dir=out, exclusions=exclusions)
    res = pipe.run()
    det = res["detectors"]["det"]
    assert det["overall"]["sample_count"] == 9 and det["overall"]["stego_count"] == 6
    subs = det["hygiene_subsets"]
    assert set(subs) == {ex.DELEAKED, ex.DELEAKED_BIT0, ex.TWO_PLANE}
    assert subs[ex.DELEAKED]["sample_count"] == 6           # cover 04001's three images out
    assert subs[ex.DELEAKED_BIT0]["sample_count"] == 5      # and the two-plane image
    assert subs[ex.TWO_PLANE]["sample_count"] == 1 and subs[ex.TWO_PLANE]["clean_count"] == 0
    assert subs[ex.TWO_PLANE]["recall"] == 0.0 and subs[ex.DELEAKED_BIT0]["recall"] == 100.0
    assert res["execution"]["exclusions"]["leaked_test_covers"] == 1
    tags = pd.read_csv(out / "predictions.csv").set_index("rel_path")["hygiene"]
    assert tags[TWO_PLANE] == "two_plane" and tags["ds/test/clean/04001.png"] == "leaked_cover"
    report = (out / "evaluation_report.md").read_text(encoding="utf-8")
    assert "Split-hygiene subsets" in report and "deleaked_bit0_scope" in report


def test_pipeline_without_exclusions_is_unchanged(test_manifest, tmp_path):
    manifest, root = test_manifest
    res = EvaluationPipeline(StegoEvaluationDataset(manifest, project_root=root),
                             [PathDetector("det")], output_dir=tmp_path / "e").run()
    assert res["detectors"]["det"]["hygiene_subsets"] == {}
    assert res["execution"]["exclusions"] is None
    assert "hygiene" not in pd.read_csv(tmp_path / "e" / "predictions.csv").columns


# --- decision-policy tools -------------------------------------------------------------------

def _components(directory: Path, split: str, items):
    """items: (rel_path, label, family, spatial, vote, evidence)."""
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / f"components_{split}_spatial.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "label", "algorithm", "variant", "height", "width", "spatial_score",
                    "spatial_error", "spatial_not_applicable"])
        for p, l, fam, s, _, _ in items:
            w.writerow([p, l, fam, "plain", 512, 512, s, "", ""])
    with open(directory / f"components_{split}_classical.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rel_path", "label", "algorithm", "family", "height", "width", "classical_vote",
                    "classical_error", "payload_evidence", "payload_error"])
        for p, l, fam, _, v, e in items:
            w.writerow([p, l, fam, fam, 512, 512, v, "", e, ""])
    (directory / f"components_{split}_spatial.meta.json").write_text(json.dumps(
        {"manifest": f"data/processed/manifest_{split}.csv", "spatial_model_sha256": "abc"}))


def _split_items(prefix, rng, n=12):
    items = []
    for i in range(n):
        cid = f"0{4001 + i}"
        items.append((f"ds/{prefix}/clean/{cid}.png", 0, "clean", float(rng.uniform(0, 0.3)), 0.0, 0.0))
        items.append((f"ds/{prefix}/stego/image_{cid}_js_0.png", 1, "js", float(rng.uniform(0.7, 1)), 1.0, 9.0))
    return items


def test_compare_tool_reports_subsets(tmp_path, exclusions):
    items = _split_items("test", np.random.default_rng(1))
    items.append((TWO_PLANE, 1, "js", 0.05, 0.0, 0.0))  # missed: no payload evidence, low scores
    _components(tmp_path, "test", items)
    out = tmp_path / "cmp.json"
    common = ["--split", "test", "--classical", str(tmp_path / "components_test_classical.csv"),
              "--a_spatial", str(tmp_path / "components_test_spatial.csv"),
              "--b_spatial", str(tmp_path / "components_test_spatial.csv"),
              "--a_name", "a", "--b_name", "b", "--a_policy", str(tmp_path / "none_a.json"),
              "--b_policy", str(tmp_path / "none_b.json"), "--out", str(out),
              "--exclusions", str(tmp_path / "split_exclusions.json")]
    cmp_tool.main(common)
    res = json.loads(out.read_text())
    subs = res["a"]["subsets"]
    assert res["a"]["n"] == 25
    assert subs[ex.DELEAKED]["n"] == 23 and subs[ex.DELEAKED_BIT0]["n"] == 22
    assert subs[ex.TWO_PLANE]["n"] == 1 and subs[ex.TWO_PLANE]["stego"]["n"] == 1
    assert subs[ex.TWO_PLANE]["per_family"]["js"]["detected_pct"] == 0.0
    assert res["exclusions"]["two_plane_stego"] == 1

    cmp_tool.main(common + ["--no_exclusions"])
    assert "subsets" not in json.loads(out.read_text())["a"]


def test_fit_tool_reports_subsets_without_changing_the_fit(tmp_path, exclusions):
    rng = np.random.default_rng(2)
    comp = tmp_path / "components"
    _components(comp, "val", _split_items("val", rng))
    _components(comp, "test", _split_items("test", rng))
    exc_file = str(tmp_path / "split_exclusions.json")
    fit_tool.main(["--components", str(comp), "--out", str(tmp_path / "with"), "--exclusions", exc_file])
    fit_tool.main(["--components", str(comp), "--out", str(tmp_path / "without"), "--no_exclusions"])
    with_ = json.loads((tmp_path / "with" / "results.json").read_text())
    without = json.loads((tmp_path / "without" / "results.json").read_text())
    assert with_["chosen"]["fit"] == without["chosen"]["fit"]
    name = "fitted policy (+ payload rule)"
    subs = with_["test_results"][name]["subsets"]
    assert subs[ex.DELEAKED]["n"] == 22 and subs[ex.DELEAKED]["n_clean"] == 11
    assert subs[ex.TWO_PLANE]["n"] == 0
    assert with_["test_results"][name]["n"] == 24
    assert without["exclusions"] is None and without["test_results"][name]["subsets"] == {}
    assert "Split-hygiene subsets" in (tmp_path / "with" / "summary.md").read_text(encoding="utf-8")
