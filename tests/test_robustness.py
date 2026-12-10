"""
Robustness pipeline tests: transforms, payload-integrity classification, safety guards
(split isolation, originals untouched, output outside the dataset), PNG/JPEG separation and
end-to-end report provenance. Uses synthetic cover/stego pairs built like the real dataset:
RGBA cover with metadata, RGB stego with sequential LSB replacement from sample 0.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, PngImagePlugin

from app.robustness import (RobustnessGuardError, RobustnessPipeline, TRANSFORMS,
                            apply_transform, assess_payload, check_split_isolation,
                            lsb_plane_change, payload_extent, select_cover_groups,
                            select_transforms)
from app.robustness.payload import load_rgb
from app.robustness.pipeline import assert_output_outside, compute_transform_metrics
from app.robustness.report import classify_weaknesses

SIZE = 96


def _textured_rgb(seed, size=SIZE):
    """Smooth, natural-ish texture (low LSB entropy in flat parts, like graphics)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    base = 90 + 60 * np.sin(xx / 9.0 + seed) + 40 * np.cos(yy / 13.0)
    img = np.stack([base, base * 0.8 + 20, 200 - base * 0.5], axis=-1)
    img += rng.normal(0, 2.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _embed(cover_rgb, n_bits, seed):
    rng = np.random.default_rng(seed)
    flat = cover_rgb.reshape(-1).copy()
    bits = rng.integers(0, 2, n_bits, dtype=np.uint8)
    flat[:n_bits] = (flat[:n_bits] & 0xFE) | bits
    return flat.reshape(cover_rgb.shape)


def _save_cover(path, rgb):
    alpha = np.full(rgb.shape[:2], 255, np.uint8)
    alpha[:8, :8] = 0  # some transparency, like the dataset covers
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "www.inkscape.org")
    Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(path, pnginfo=info, dpi=(96, 96))


@pytest.fixture
def pair(tmp_path):
    cover = _textured_rgb(1)
    stego = _embed(cover, 3 * SIZE * 20, seed=7)  # payload spans the first 20 rows
    cpath, spath = tmp_path / "c.png", tmp_path / "s.png"
    _save_cover(cpath, cover)
    Image.fromarray(stego, "RGB").save(spath)
    return cpath, spath


def _status(pair, tmp_path, name):
    cpath, spath = pair
    t = TRANSFORMS[name]
    out = apply_transform(t, spath, tmp_path / name)
    stego_rgb = load_rgb(spath)
    ext = payload_extent(load_rgb(cpath), stego_rgb)
    return assess_payload(stego_rgb, load_rgb(out), ext, t.point_map), out


# --- transforms -----------------------------------------------------------------------------

def test_registry_separates_domains_and_records_params():
    names = list(TRANSFORMS)
    assert names[0] == "original_copy"
    jpeg = [t for t in TRANSFORMS.values() if t.domain == "jpeg"]
    assert jpeg and all(t.ext == ".jpg" and t.params["format"] == "JPEG" for t in jpeg)
    assert all(t.domain == "spatial" and t.ext == ".png" for t in TRANSFORMS.values()
               if t not in jpeg)
    for fam in ("resize", "crop", "color", "metadata", "recompression", "jpeg_recompression"):
        assert any(t.family == fam for t in TRANSFORMS.values()), fam
    for t in TRANSFORMS.values():
        json.dumps(t.describe())  # parameters must be serialisable for the report


def test_select_transforms_always_includes_baseline_and_rejects_unknown():
    chosen = select_transforms(["crop_bottom_64"])
    assert [t.name for t in chosen] == ["original_copy", "crop_bottom_64"]
    with pytest.raises(ValueError):
        select_transforms(["no_such_transform"])


def test_transforms_are_deterministic(pair, tmp_path):
    _, spath = pair
    for name in ("png_recompress_l9", "color_palette256", "resize_lanczos_0p9", "jpeg_q75_420"):
        a = apply_transform(TRANSFORMS[name], spath, tmp_path / "a")
        b = apply_transform(TRANSFORMS[name], spath, tmp_path / "b")
        assert a.read_bytes() == b.read_bytes(), name


def test_apply_transform_never_overwrites_source(pair, tmp_path):
    _, spath = pair
    before = spath.read_bytes()
    with pytest.raises(ValueError):
        apply_transform(TRANSFORMS["png_recompress_l0"], spath, spath.parent)
    assert spath.read_bytes() == before


def test_metadata_transforms_keep_or_strip_as_declared(pair, tmp_path):
    cpath, _ = pair
    kept = apply_transform(TRANSFORMS["png_recompress_l9"], cpath, tmp_path / "k")
    stripped = apply_transform(TRANSFORMS["metadata_strip"], cpath, tmp_path / "s")
    normal = apply_transform(TRANSFORMS["container_normalize"], cpath, tmp_path / "n")
    with Image.open(kept) as k, Image.open(stripped) as s, Image.open(normal) as n:
        assert k.text.get("Software") == "www.inkscape.org" and k.mode == "RGBA"
        assert not s.text and "dpi" not in s.info and s.mode == "RGBA"
        assert not n.text and n.mode == "RGB"


def test_crop_larger_than_image_is_not_applicable(tmp_path):
    small = tmp_path / "tiny.png"
    Image.fromarray(np.zeros((6, 6, 3), np.uint8)).save(small)
    from app.robustness import TransformNotApplicable
    with pytest.raises(TransformNotApplicable):
        apply_transform(TRANSFORMS["crop_topleft_8"], small, tmp_path / "o")


# --- payload integrity ---------------------------------------------------------------------

def test_payload_extent_matches_embedding(pair):
    cpath, spath = pair
    ext = payload_extent(load_rgb(cpath), load_rgb(spath))
    assert ext["status"] == "ok"
    assert ext["n_samples"] <= 3 * SIZE * 20 and ext["n_samples"] > 3 * SIZE * 19
    assert ext["last_row"] == 19


def test_payload_extent_flags_unrelated_pair_and_empty_payload():
    a = _textured_rgb(1)
    b = a.copy()
    b[0, 0, 0] ^= 0x80
    assert payload_extent(a, b)["status"] == "unverified"
    assert payload_extent(a, a)["status"] == "empty"
    assert payload_extent(a, a[:10])["status"] == "unverified"


@pytest.mark.parametrize("name", ["original_copy", "png_recompress_l0", "png_recompress_l9",
                                  "metadata_strip", "metadata_inject", "container_normalize",
                                  "color_rgba", "crop_bottom_64"])
def test_lossless_transforms_preserve_payload(pair, tmp_path, name):
    res, _ = _status(pair, tmp_path, name)
    assert res["payload_status"] == "preserved"
    assert res["payload_seq_extractable"] and res["payload_ber"] == 0.0


@pytest.mark.parametrize("name", ["resize_nearest_x2", "crop_topleft_8", "crop_right_64"])
def test_geometric_transforms_keep_bits_but_break_extraction(pair, tmp_path, name):
    res, _ = _status(pair, tmp_path, name)
    assert res["payload_status"] == "altered_intact"
    assert not res["payload_seq_extractable"]
    assert res["payload_ber"] == 0.0 and 0 < res["payload_retained_fraction"] <= 1.0


@pytest.mark.parametrize("name", ["jpeg_q75_420", "jpeg_q95_444", "color_grayscale",
                                  "resize_bilinear_half", "color_ycbcr_roundtrip"])
def test_lossy_transforms_invalidate_payload(pair, tmp_path, name):
    res, _ = _status(pair, tmp_path, name)
    assert res["payload_status"] in ("altered_corrupted", "destroyed")
    assert res["payload_ber"] > 0.01


def test_crop_that_removes_payload_rows_destroys_it(tmp_path):
    cover = _textured_rgb(3)
    stego = _embed(cover, 3 * 5, seed=1)  # 5 pixels in row 0 only
    t = TRANSFORMS["crop_topleft_8"]
    Image.fromarray(stego).save(tmp_path / "s.png")
    out = apply_transform(t, tmp_path / "s.png", tmp_path / "o")
    res = assess_payload(stego, load_rgb(out), payload_extent(cover, stego), t.point_map)
    assert res["payload_status"] == "destroyed" and res["payload_retained_fraction"] == 0.0


def test_random_lsb_replacement_counts_as_destroyed():
    cover = _textured_rgb(2)
    stego = _embed(cover, 3 * SIZE * 30, seed=3)
    noisy = _embed(stego, stego.size, seed=99)  # fresh random LSBs everywhere
    res = assess_payload(stego, noisy, payload_extent(cover, stego),
                         TRANSFORMS["original_copy"].point_map)
    assert res["payload_status"] == "destroyed"
    assert 0.4 < res["payload_ber"] < 0.6


def test_lsb_plane_change_detects_identity_and_change():
    a = _textured_rgb(4)
    ident = TRANSFORMS["original_copy"].point_map
    assert lsb_plane_change(a, a.copy(), ident) == {"pixels_identical": True, "lsb_change_rate": 0.0}
    b = a ^ 1
    assert lsb_plane_change(a, b, ident)["lsb_change_rate"] == 1.0


# --- safety guards ---------------------------------------------------------------------------

def _manifest(tmp_path, cover_ids, name):
    rows = []
    for cid in cover_ids:
        rows.append({"rel_path": f"ds/{cid}.png", "label": 0, "algorithm": "clean",
                     "variant": "clean", "cover_id": cid})
        rows.append({"rel_path": f"ds/{cid}_js.png", "label": 1, "algorithm": "js",
                     "variant": "plain", "cover_id": cid})
    p = tmp_path / name
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def test_split_isolation_rejects_cover_leakage(tmp_path):
    test_m = _manifest(tmp_path, ["a", "b"], "test.csv")
    train_m = _manifest(tmp_path, ["b", "c"], "train.csv")
    val_m = _manifest(tmp_path, ["d"], "val.csv")
    ok = check_split_isolation(["a"], test_m, [train_m, val_m], tmp_path)
    assert all(c["overlap"] == 0 for c in ok["checked_manifests"])
    with pytest.raises(RobustnessGuardError, match="leakage"):
        check_split_isolation(["a", "b"], test_m, [train_m, val_m], tmp_path)
    with pytest.raises(RobustnessGuardError):
        check_split_isolation(["a"], test_m, [test_m], tmp_path)


def test_output_inside_dataset_is_refused(tmp_path):
    ds = tmp_path / "dataset"
    ds.mkdir()
    with pytest.raises(RobustnessGuardError):
        assert_output_outside(ds / "robustness", [ds])
    assert_output_outside(tmp_path / "reports", [ds])


@pytest.mark.skipif(os.name != "nt", reason="NTFS junction")
def test_output_through_junction_into_dataset_is_refused(tmp_path):
    import subprocess
    ds = tmp_path / "dataset"
    ds.mkdir()
    link = tmp_path / "archive (1)"
    r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(ds)], capture_output=True)
    if r.returncode != 0:
        pytest.skip("cannot create junction")
    with pytest.raises(RobustnessGuardError):
        assert_output_outside(link / "out", [Path(os.path.realpath(ds))])


def test_select_cover_groups_keeps_whole_groups_deterministically(tmp_path):
    df = pd.read_csv(_manifest(tmp_path, [f"{i:03d}" for i in range(20)], "m.csv"))
    a = select_cover_groups(df, 5, seed=1)
    b = select_cover_groups(df, 5, seed=1)
    assert a.equals(b) and a["cover_id"].nunique() == 5
    assert (a.groupby("cover_id")["label"].agg(sorted) == pd.Series([[0, 1]] * 5,
            index=sorted(a["cover_id"].unique()))).all()


# --- end-to-end ------------------------------------------------------------------------------

@pytest.fixture
def mini_project(tmp_path):
    """A project root with an RGBA/RGB cover-stego dataset and test/train/val manifests."""
    root = tmp_path / "proj"
    img_dir = root / "dataset" / "test"
    img_dir.mkdir(parents=True)
    rows, train_rows = [], []
    for i in range(6):
        cid = f"{i:05d}"
        cover = _textured_rgb(10 + i)
        _save_cover(img_dir / f"{cid}.png", cover)
        rows.append({"rel_path": f"dataset/test/{cid}.png", "label": 0, "algorithm": "clean",
                     "variant": "clean", "cover_id": cid})
        for fam, nbits in (("js", 3 * SIZE * 40), ("ethereum", 3 * 60)):
            name = f"image_{cid}_{fam}.png"
            Image.fromarray(_embed(cover, nbits, seed=i)).save(img_dir / name)
            rows.append({"rel_path": f"dataset/test/{name}", "label": 1, "algorithm": fam,
                         "variant": "plain", "cover_id": cid})
        train_rows.append({"rel_path": f"x/{i}.png", "label": 0, "cover_id": f"9{cid}"})
    (root / "data").mkdir()
    pd.DataFrame(rows).to_csv(root / "data" / "test.csv", index=False)
    pd.DataFrame(train_rows).to_csv(root / "data" / "train.csv", index=False)
    thr = {"rs_analysis": {"strategy": "target_fpr", "target_fpr": 0.0, "target_met": True,
                           "selected_threshold": 0.5}}
    (root / "data" / "thr.json").write_text(json.dumps(thr))
    return root


def test_end_to_end_report_is_reproducible_and_separated(mini_project):
    root = mini_project
    src_files = sorted((root / "dataset").rglob("*.png"))
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in src_files}
    names = ["metadata_strip", "container_normalize", "crop_topleft_8", "color_grayscale",
             "jpeg_q75_420"]
    pipe = RobustnessPipeline(manifest="data/test.csv", output_dir="out/run", n_covers=4,
                              seed=3, detectors=["chi_square", "rs_analysis", "dct_histogram"],
                              transforms=names, threshold_files=["data/thr.json"],
                              holdout_check_manifests=["data/train.csv"], workers=1,
                              n_bootstrap=20, project_root=root)
    res = pipe.run()
    out = root / "out" / "run"

    # originals untouched; copies made; transformed files deleted by default
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in src_files} == before
    assert res["safety"]["originals_unchanged"] and res["safety"]["copies_verified"] == 12
    assert len(list((out / "copies" / "original").rglob("*.png"))) == 12
    assert not list((out / "copies" / "jpeg_q75_420").rglob("*.jpg"))

    # provenance
    for k in ("manifest_sha256", "seed", "n_bootstrap"):
        assert k in res["config"]
    assert res["dataset"]["n_cover_groups"] == 4 and len(res["dataset"]["cover_ids"]) == 4
    assert res["thresholds"]["rs_analysis"]["threshold"] == 0.5
    assert len(res["thresholds"]["rs_analysis"]["source_sha256"]) == 64
    assert {t["name"] for t in res["transforms"]} == set(names) | {"original_copy"}
    assert "app/robustness/payload.py" in res["code_sha256"]
    assert res["environment"]["numpy"]

    per = pd.read_csv(out / "per_image.csv", dtype={"cover_id": str})
    assert len(per) == 12 * (len(names) + 1)
    assert per["source_sha256"].str.len().eq(64).all()
    assert per["out_sha256"].str.len().eq(64).all()
    # dct_histogram only ever runs on JPEG copies
    assert per.loc[per["domain"] == "spatial", "dct_histogram_score"].isna().all()
    assert per.loc[per["domain"] == "jpeg", "dct_histogram_score"].notna().all()
    stego = per[per["label"] == 1]
    assert (stego.loc[stego["transform"] == "metadata_strip", "payload_status"] == "preserved").all()
    assert set(stego.loc[stego["transform"] == "jpeg_q75_420", "payload_status"]) <= {
        "altered_corrupted", "destroyed"}
    # ethereum payload (row 0 only) is removed by the 8 px top crop
    eth = stego[(stego["transform"] == "crop_topleft_8") & (stego["algorithm"] == "ethereum")]
    assert (eth["payload_status"] == "destroyed").all()
    # identical pixels after container normalisation => identical detector scores
    base = per[per["transform"] == "original_copy"].set_index("rel_path")
    norm = per[per["transform"] == "container_normalize"].set_index("rel_path")
    assert norm["pixels_identical"].all()
    assert np.allclose(norm.loc[base.index, "rs_analysis_score"], base["rs_analysis_score"])

    tm = pd.read_csv(out / "transformed_manifest.csv")
    assert set(tm["split"]) == {"test"}

    # metrics are domain-separated and the report sections exist
    domains = {(m["transform"], m["domain"]) for m in res["metrics"]}
    assert ("jpeg_q75_420", "jpeg") in domains
    assert all(d == "spatial" for t, d in domains if t != "jpeg_q75_420")
    md = (out / "robustness_report.md").read_text(encoding="utf-8")
    spatial_sec = md.split("## 5.")[1].split("## 6.")[0]
    assert "jpeg_q75_420" not in spatial_sec
    assert "## 6. JPEG-domain inputs" in md and "Robustness weaknesses" in md
    assert (out / "robustness_dashboard.html").read_text(encoding="utf-8").startswith("<!doctype html>")

    # the report can be rebuilt from per_image.csv alone, with identical metrics
    rebuilt = RobustnessPipeline.rebuild_report(out, project_root=root)
    assert rebuilt["metrics"] == res["metrics"]


def test_pipeline_refuses_leaky_holdout(mini_project):
    root = mini_project
    df = pd.read_csv(root / "data" / "test.csv")
    df.head(3).to_csv(root / "data" / "leaky_train.csv", index=False)
    pipe = RobustnessPipeline(manifest="data/test.csv", output_dir="out/leak", n_covers=None,
                              detectors=["chi_square"], transforms=["metadata_strip"],
                              threshold_files=[], holdout_check_manifests=["data/leaky_train.csv"],
                              project_root=root)
    with pytest.raises(RobustnessGuardError):
        pipe.run()
    assert not (root / "out" / "leak").exists()


def test_pipeline_refuses_output_inside_dataset(mini_project):
    root = mini_project
    pipe = RobustnessPipeline(manifest="data/test.csv", output_dir="dataset/test/robust",
                              n_covers=2, detectors=["chi_square"], transforms=["metadata_strip"],
                              threshold_files=[], holdout_check_manifests=[], project_root=root)
    with pytest.raises(RobustnessGuardError):
        pipe.run()
    assert not (root / "dataset" / "test" / "robust").exists()


# --- metrics and weakness rules -----------------------------------------------------------

def _rows(transform, scores_clean, scores_stego, status="preserved", pixels_identical=False):
    rows = []
    for i, (c, s) in enumerate(zip(scores_clean, scores_stego)):
        rows.append({"transform": transform, "cover_id": str(i), "rel_path": f"c{i}", "label": 0,
                     "payload_status": "no_payload", "pixels_identical": pixels_identical,
                     "d_score": c, "d_pred_default": int(c >= 0.5)})
        rows.append({"transform": transform, "cover_id": str(i), "rel_path": f"s{i}", "label": 1,
                     "payload_status": status, "pixels_identical": pixels_identical,
                     "d_score": s, "d_pred_default": int(s >= 0.5)})
    return rows


def test_metrics_exclude_invalid_positives_and_flag_lost_detection():
    import app.robustness.report as rp
    rng = np.random.default_rng(0)
    clean = rng.uniform(0.0, 0.4, 40)
    stego = rng.uniform(0.6, 1.0, 40)
    rows = _rows("original_copy", clean, stego, pixels_identical=True)
    rows += _rows("crop_bottom_64", clean, rng.uniform(0.0, 0.4, 40))          # payload kept, lost
    rows += _rows("jpeg_q75_420", clean, rng.uniform(0.0, 0.4, 40), "destroyed")
    rows += _rows("metadata_strip", clean, stego, pixels_identical=True)       # invariant
    per = pd.DataFrame(rows)
    thr = {"d": {"threshold": 0.5, "source": "t"}}
    metrics = compute_transform_metrics(per, ["d"], thr, n_boot=200, seed=0)
    by = {m["transform"]: m for m in metrics}
    assert by["original_copy"]["auc_payload_verified"] == 1.0
    assert by["jpeg_q75_420"]["auc_payload_verified"] is None
    assert by["jpeg_q75_420"]["n_stego_payload_invalid"] == 40
    assert by["jpeg_q75_420"]["tpr_payload_present"] is None
    assert by["jpeg_q75_420"]["flag_rate_payload_invalid"] == 0.0
    ci = by["crop_bottom_64"]["delta_auc_payload_verified_ci95"]
    assert ci[1] < 0
    assert by["metadata_strip"]["scores_identical_to_original"]

    results = {"metrics": metrics, "models": {}, "config": {"detectors": ["d"]}}
    f = rp.classify_weaknesses(results)
    kinds = {(w["kind"], w["transform"]) for w in f["weaknesses"]}
    assert ("detection lost while payload is present", "crop_bottom_64") in kinds
    assert not any(w["transform"] == "jpeg_q75_420" for w in f["weaknesses"])  # other domain
    assert {"detector": "d", "transform": "metadata_strip", "algorithm": "all",
            "evidence": "decoded pixels identical for all images and every score unchanged"} \
        in f["verified_invariances"]


def test_uninformative_detector_gets_no_robustness_verdict():
    rng = np.random.default_rng(1)
    rows = _rows("original_copy", rng.uniform(0, 1, 40), rng.uniform(0, 1, 40))
    rows += _rows("crop_bottom_64", rng.uniform(0, 1, 40), rng.uniform(0, 0.2, 40))
    metrics = compute_transform_metrics(pd.DataFrame(rows), ["d"], {}, n_boot=50)
    f = classify_weaknesses({"metrics": metrics, "models": {}, "config": {"detectors": ["d"]}})
    assert f["not_assessable"] and f["not_assessable"][0]["detector"] == "d"
    assert not any(w["kind"] == "detection lost while payload is present" for w in f["weaknesses"])


def test_srnet_without_validated_auc_is_not_assessable():
    rows = _rows("original_copy", [0.1] * 10, [0.9] * 10)
    metrics = compute_transform_metrics(pd.DataFrame(rows).rename(
        columns={"d_score": "srnet_score", "d_pred_default": "srnet_pred_default"}),
        ["srnet"], {}, n_boot=10)
    f = classify_weaknesses({"metrics": metrics, "config": {"detectors": ["srnet"]},
                             "models": {"srnet": {"sha256": "ab" * 32, "validated_ranking": False}}})
    assert f["not_assessable"][0]["detector"] == "srnet"


def test_per_family_rows_give_verdicts_the_pooled_auc_would_hide():
    """A detector that only works on one family must still be assessed on that family."""
    rng = np.random.default_rng(5)
    n = 40
    rows = []
    for tr, strong_scores in (("original_copy", rng.uniform(0.6, 1.0, n)),
                              ("resize_nearest_x2", rng.uniform(0.0, 0.4, n))):
        for i in range(n):
            base = {"transform": tr, "cover_id": str(i), "pixels_identical": False}
            rows.append({**base, "rel_path": f"c{i}", "label": 0, "algorithm": "clean",
                         "payload_status": "no_payload", "d_score": rng.uniform(0.0, 0.4)})
            rows.append({**base, "rel_path": f"big{i}", "label": 1, "algorithm": "big",
                         "payload_status": "preserved" if tr == "original_copy" else "altered_intact",
                         "d_score": strong_scores[i]})
            for k in range(5):  # five undetectable families dilute the pooled AUC below 0.6
                rows.append({**base, "rel_path": f"tiny{k}_{i}", "label": 1, "algorithm": f"tiny{k}",
                             "payload_status": "preserved" if tr == "original_copy" else "altered_intact",
                             "d_score": rng.uniform(0.0, 0.4)})
    per = pd.DataFrame(rows)
    per["d_pred_default"] = (per["d_score"] >= 0.5).astype(int)
    metrics = compute_transform_metrics(per, ["d"], {"d": {"threshold": 0.5, "source": "t"}}, n_boot=100)
    assert {m["algorithm"] for m in metrics} == {"all", "big"} | {f"tiny{k}" for k in range(5)}
    f = classify_weaknesses({"metrics": metrics, "models": {}, "config": {"detectors": ["d"]},
                             "payload_status": []})
    sig = {(x["detector"], x["algorithm"]): x["assessable"] for x in f["baseline_signal"]}
    assert sig[("d", "big")] and not sig[("d", "all")] and not sig[("d", "tiny0")]
    lost = [w for w in f["weaknesses"] if w["kind"] == "detection lost while payload is present"]
    assert [(w["algorithm"], w["transform"]) for w in lost] == [("big", "resize_nearest_x2")]


def test_flagging_destroyed_copies_is_a_weakness_but_corrupted_is_an_observation():
    rng = np.random.default_rng(6)
    n = 40
    rows = _rows("original_copy", rng.uniform(0, 0.4, n), rng.uniform(0.6, 1, n))
    rows += _rows("jpeg_q75_420", rng.uniform(0, 0.4, n), rng.uniform(0.6, 1, n), "destroyed")
    rows += _rows("resize_lanczos_0p9", rng.uniform(0, 0.4, n), rng.uniform(0.6, 1, n),
                  "altered_corrupted")
    rows += _rows("color_grayscale", rng.uniform(0, 0.4, n), rng.uniform(0.6, 1, n), "destroyed")
    metrics = compute_transform_metrics(pd.DataFrame(rows), ["d"],
                                        {"d": {"threshold": 0.5, "source": "t"}}, n_boot=20)
    f = classify_weaknesses({"metrics": metrics, "models": {}, "config": {"detectors": ["d"]},
                             "payload_status": []})
    kinds = {(w["kind"], w["transform"]) for w in f["weaknesses"]}
    assert ("flags copies whose payload was destroyed", "color_grayscale") in kinds
    assert not any(w["transform"] == "resize_lanczos_0p9" for w in f["weaknesses"])
    assert any(o["transform"] == "resize_lanczos_0p9" for o in f["observations"])
    # JPEG copies are reported in their own section, never as spatial weaknesses
    assert not any(w["transform"] == "jpeg_q75_420" for w in f["weaknesses"])


def test_pipeline_refuses_checkpoint_swapped_mid_run(mini_project, monkeypatch):
    import app.robustness.pipeline as pl
    hashes = iter(["a" * 64, "b" * 64])
    monkeypatch.setattr(pl, "checkpoint_info", lambda path: {"path": str(path), "sha256": next(hashes)})
    monkeypatch.setattr(pl, "_process_group", lambda job: [])
    pipe = RobustnessPipeline(manifest="data/test.csv", output_dir="out/swap", n_covers=2,
                              detectors=["srnet"], transforms=["metadata_strip"],
                              threshold_files=[], holdout_check_manifests=[],
                              project_root=mini_project)
    with pytest.raises(RobustnessGuardError, match="checkpoint changed"):
        pipe.run()


def _png_chunks(path):
    with Image.open(path) as im:
        return im.mode, dict(getattr(im, "text", {}) or {}), "dpi" in im.info


@pytest.mark.parametrize("name", [n for n, t in TRANSFORMS.items() if t.pixel_transform])
def test_pixel_transforms_treat_rgba_covers_and_rgb_stego_identically(tmp_path, name):
    """An RGBA+metadata cover must be processed exactly like its RGB decode (the form stego
    files have), otherwise transformed clean and stego copies differ beyond the payload.
    Regression: Pillow premultiplies alpha when resampling RGBA, which changed ~3% of a real
    cover's pixels under bilinear/Lanczos resizing."""
    rgb = _textured_rgb(21, size=96)
    alpha = np.full((96, 96), 255, np.uint8)
    alpha[::3, ::2] = 0  # scattered fully transparent pixels, like the dataset covers
    info = PngImagePlugin.PngInfo()
    info.add_text("Software", "www.inkscape.org")
    Image.fromarray(np.dstack([rgb, alpha]), "RGBA").save(tmp_path / "cover.png", pnginfo=info,
                                                         dpi=(768, 768))
    Image.fromarray(rgb, "RGB").save(tmp_path / "as_stego.png")
    t = TRANSFORMS[name]
    a = apply_transform(t, tmp_path / "cover.png", tmp_path / "a")
    b = apply_transform(t, tmp_path / "as_stego.png", tmp_path / "b")
    assert np.array_equal(load_rgb(a), load_rgb(b)), name
    if t.ext == ".png":
        assert _png_chunks(a) == _png_chunks(b)  # same mode, no class-specific chunks
        assert not _png_chunks(a)[1] and not _png_chunks(a)[2]
    assert t.describe()["input"].startswith("RGB decode")


def test_container_transforms_keep_the_source_container(pair, tmp_path):
    cpath, spath = pair
    for name in ("png_recompress_l0", "metadata_inject"):
        assert not TRANSFORMS[name].pixel_transform
        out = apply_transform(TRANSFORMS[name], cpath, tmp_path / name)
        assert _png_chunks(out)[0] == "RGBA" and _png_chunks(out)[1].get("Software")
