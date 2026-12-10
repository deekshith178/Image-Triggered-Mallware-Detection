"""
Split-hygiene audit (app/evaluation/split_hygiene.py, tools/audit_split_hygiene.py).

Synthetic datasets are written to tmp_path with planted problems: a re-encoded cross-split
duplicate, a near-duplicate cover, bit-1 changes, an unchanged "stego" file, a missing cover,
a shape mismatch and a mislabelled row. One test runs the real dataset on a few covers.
"""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.evaluation import split_hygiene as sh
from tools import audit_split_hygiene as tool

FIELDS = ["rel_path", "label", "algorithm", "variant", "payload_bpp", "payload_bytes",
          "lsb_changed", "cover_id"]


def structured_image(seed: int, size: int = 64) -> np.ndarray:
    """A smooth image with shapes, so perceptual hashes are stable and distinct per seed."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    img = np.zeros((size, size, 3), dtype=np.float64)
    for c in range(3):
        fx, fy, phase = rng.uniform(0.02, 0.2), rng.uniform(0.02, 0.2), rng.uniform(0, 6.3)
        img[..., c] = 127 + 100 * np.sin(fx * x * 6.3 + fy * y * 6.3 + phase)
    for _ in range(3):
        cx, cy, r = rng.integers(8, size - 8, 2).tolist() + [int(rng.integers(4, 12))]
        img[(x - cx) ** 2 + (y - cy) ** 2 < r * r] = rng.integers(0, 256, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


def embed(cover: np.ndarray, n: int = 300, seed: int = 0) -> np.ndarray:
    """Set the first n samples' bit 0 to random message bits (the dataset's layout)."""
    rng = np.random.default_rng(seed)
    flat = cover.reshape(-1).copy()
    flat[:n] = (flat[:n] & 0xFE) | rng.integers(0, 2, n, dtype=np.uint8)
    flat[0] ^= 1  # guarantee at least one change
    return flat.reshape(cover.shape)


class Dataset:
    """Writes PNGs under tmp_path/ds/<split>/{clean,stego}/ and manifest_<name>.csv files."""

    def __init__(self, root: Path):
        self.root = root
        self.manifest_dir = root / "processed"
        self.manifest_dir.mkdir()
        self.rows = {}

    def add(self, manifest: str, split: str, kind: str, name: str, rgb: np.ndarray, label: int,
            cover_id: str, family: str = "js", rgba: bool = False, **save_kw) -> str:
        rel = f"ds/{split}/{kind}/{name}.png"
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.fromarray(rgb)
        if rgba:
            img = img.convert("RGBA")
        img.save(path, **save_kw)
        self.rows.setdefault(manifest, []).append(
            {"rel_path": rel, "label": label, "algorithm": "clean" if label == 0 else family,
             "variant": "clean" if label == 0 else "plain", "payload_bpp": "", "payload_bytes": "",
             "lsb_changed": "", "cover_id": cover_id})
        return rel

    def cover_and_stego(self, manifest, split, cover_id, seed, rgba=True):
        cover = structured_image(seed)
        self.add(manifest, split, "clean", cover_id, cover, 0, cover_id, rgba=rgba)
        self.add(manifest, split, "stego", f"image_{cover_id}_js_0", embed(cover, seed=seed), 1, cover_id)
        return cover

    def write(self, names=None):
        for name in names or self.rows:
            with open(self.manifest_dir / f"manifest_{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(self.rows.get(name, []))
        return {n: sh.DEFAULT_MANIFESTS.get(n, n) for n in (names or self.rows)}


def run(ds: Dataset, manifests=None):
    groups = ds.write(manifests)
    records = sh.scan(sh.load_rows(ds.manifest_dir, groups), root=ds.root)
    near = sh.find_near_duplicates(records, root=ds.root)
    return records, sh.summarize(records, near)


@pytest.fixture
def clean_ds(tmp_path):
    ds = Dataset(tmp_path)
    for i, cid in enumerate(["001", "002"]):
        ds.cover_and_stego("train", "train", cid, seed=10 + i)
    ds.cover_and_stego("val", "val", "101", seed=20)
    ds.cover_and_stego("test", "test", "201", seed=30)
    return ds


# --- building blocks ---------------------------------------------------------------------

def test_pixel_hash_ignores_encoding_but_not_shape():
    a = structured_image(1)
    assert sh.pixel_sha256(a) == sh.pixel_sha256(a.copy())
    flat = a.reshape(1, -1, 3)
    assert sh.pixel_sha256(flat) != sh.pixel_sha256(a)


def test_perceptual_hash_is_stable_under_lsb_noise_and_differs_between_images():
    a = structured_image(1)
    noisy = embed(a, n=a.size)
    assert sh.hamming_to_many(sh.perceptual_hash(a), np.array([sh.perceptual_hash(noisy)], np.uint64))[0] <= 2
    others = np.array([sh.perceptual_hash(structured_image(s)) for s in range(2, 12)], dtype=np.uint64)
    assert sh.hamming_to_many(sh.perceptual_hash(a), others).min() > sh.PHASH_CANDIDATE_MAX_DISTANCE


def test_hamming_to_many_counts_bits():
    vals = np.array([0, 1, 0xFF, 2 ** 64 - 1], dtype=np.uint64)
    assert sh.hamming_to_many(0, vals).tolist() == [0, 1, 8, 64]


def test_psnr_identical_and_resized():
    a = structured_image(3)
    assert sh.psnr(a, a) == float("inf")
    assert sh.psnr(a, np.clip(a.astype(int) + 1, 0, 255).astype(np.uint8)) > 40
    assert np.isfinite(sh.psnr(a, structured_image(3, size=32)))


@pytest.mark.parametrize("change, status", [
    (lambda c: embed(c), "ok"),
    (lambda c: c.copy(), "identical_to_cover"),
    (lambda c: c ^ np.uint8(2), "changes_above_lsb"),
    (lambda c: c[:-1], "shape_mismatch"),
])
def test_compare_pair_statuses(change, status):
    cover = structured_image(4)
    result = sh.compare_pair(cover, change(cover))
    assert result["pair_status"] == status
    if status == "ok":
        assert result["high_changed"] == 0 and result["lsb_changed"] > 0
        assert result["last_changed_sample"] < 300


# --- whole audit -------------------------------------------------------------------------

def test_clean_dataset_passes_with_rgba_covers_and_rgb_stego(clean_ds):
    records, summary = run(clean_ds)
    assert summary["passed"], summary["checks"]
    assert summary["pairs"]["status_counts"]["ok"] == 4
    assert summary["exact_duplicates"]["cross_group"] == []
    assert summary["near_duplicates"]["confirmed"] == 0
    comp = summary["composition"]
    assert comp["train/clean"]["mode"] == {"RGBA": 2} and comp["train/stego"]["mode"] == {"RGB": 2}


def test_reencoded_cross_split_duplicate_is_found_although_file_bytes_differ(clean_ds, tmp_path):
    cover = structured_image(10)  # train cover 001
    rel = clean_ds.add("test", "test", "clean", "202", cover, 0, "202", compress_level=0)
    train_file = tmp_path / "ds/train/clean/001.png"
    assert (tmp_path / rel).read_bytes() != train_file.read_bytes()
    _, summary = run(clean_ds)
    assert not summary["checks"]["no_cross_group_exact_duplicates"]
    assert not summary["passed"]
    dup = summary["exact_duplicates"]["cross_group"]
    assert len(dup) == 1 and dup[0]["groups"] == ["test", "train"]


def test_near_duplicate_cover_is_confirmed_but_unrelated_cover_is_not(clean_ds):
    base = structured_image(20)  # val cover 101
    near = np.clip(base.astype(int) + np.random.default_rng(0).integers(-2, 3, base.shape), 0, 255).astype(np.uint8)
    clean_ds.add("test", "test", "clean", "203", near, 0, "203")
    _, summary = run(clean_ds)
    nd = summary["near_duplicates"]
    assert nd["confirmed"] == 1
    assert not summary["checks"]["no_confirmed_cross_group_near_duplicates"]


def test_candidate_below_psnr_bar_is_reported_not_failed(clean_ds):
    base = structured_image(20)
    far = base.copy()
    far[:, :32] = 255 - far[:, :32]  # visibly different; max_distance=64 makes every pair a candidate
    clean_ds.add("test", "test", "clean", "204", far, 0, "204")
    groups = clean_ds.write()
    records = sh.scan(sh.load_rows(clean_ds.manifest_dir, groups), root=clean_ds.root)
    near = sh.find_near_duplicates(records, root=clean_ds.root, max_distance=64)
    assert near["candidates"] and near["confirmed"] == 0
    assert all(c["psnr_db"] < sh.NEAR_DUPLICATE_MIN_PSNR_DB for c in near["candidates"])
    assert sh.summarize(records, near)["checks"]["no_confirmed_cross_group_near_duplicates"]


def test_broken_pairs_and_label_mismatch_fail(clean_ds):
    cover = structured_image(10)
    clean_ds.add("train", "train", "stego", "image_001_js_1", cover ^ np.uint8(2), 1, "001")
    clean_ds.add("train", "train", "stego", "image_001_js_2", cover, 1, "001")
    clean_ds.add("train", "train", "stego", "image_999_js_0", embed(cover), 1, "999")
    clean_ds.add("val", "val", "stego", "image_101_js_1", structured_image(20, size=48), 1, "101")
    clean_ds.add("val", "val", "clean", "102", structured_image(21), 1, "102")  # label 1 in clean/
    _, summary = run(clean_ds)
    counts = summary["pairs"]["status_counts"]
    assert counts["changes_above_lsb"] == 1
    assert counts["identical_to_cover"] == 1
    assert counts["cover_missing"] == 2  # 999 has no cover; 102 is mislabelled so it has none
    assert counts["shape_mismatch"] == 1
    assert summary["label_mismatch"] == ["ds/val/clean/102.png"]
    assert not summary["checks"]["all_stego_rows_valid_pairs"]
    assert not summary["checks"]["labels_match_folders"]
    assert not summary["passed"]


def test_unreadable_file_is_recorded_and_fails(clean_ds, tmp_path):
    clean_ds.add("val", "val", "clean", "105", structured_image(25), 0, "105")
    (tmp_path / "ds/val/clean/105.png").write_bytes(b"not a png")
    records, summary = run(clean_ds)
    assert summary["unreadable"] == ["ds/val/clean/105.png"]
    assert not summary["checks"]["all_rows_readable"]
    rec = next(r for r in records if r["rel_path"].endswith("105.png"))
    assert rec["error"]


def test_shared_test_cover_is_scanned_once_across_test_manifests(clean_ds):
    cover = structured_image(30)
    clean_ds.rows["test_b64"] = [dict(clean_ds.rows["test"][0])]
    clean_ds.add("test_b64", "test", "stego_b64", "image_201_js_0", embed(cover, seed=5), 1, "201")
    records, summary = run(clean_ds)
    shared = [r for r in records if r["rel_path"] == "ds/test/clean/201.png"]
    assert len(shared) == 1 and shared[0]["manifests"] == "test;test_b64"
    assert summary["pairs"]["status_counts"]["ok"] == 5


def test_same_file_in_two_groups_is_rejected(clean_ds):
    clean_ds.rows["val"].append(dict(clean_ds.rows["train"][0]))
    groups = clean_ds.write()
    with pytest.raises(ValueError, match="two split groups"):
        sh.load_rows(clean_ds.manifest_dir, groups)


def test_missing_manifest_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        sh.load_rows(tmp_path, {"train": "train"})


def test_parallel_scan_matches_serial(clean_ds):
    groups = clean_ds.write()
    rows = sh.load_rows(clean_ds.manifest_dir, groups)
    key = lambda recs: sorted((r["rel_path"], r.get("pixel_sha256"), r.get("pair_status")) for r in recs)
    assert key(sh.scan(rows, root=clean_ds.root, workers=2, chunk=1)) == key(sh.scan(rows, root=clean_ds.root))


def test_cli_writes_reports_and_exit_code(clean_ds, tmp_path):
    clean_ds.write()
    out = tmp_path / "out"
    code = tool.main(["--manifest_dir", str(clean_ds.manifest_dir), "--manifests", "train,val,test",
                      "--root", str(clean_ds.root), "--workers", "1", "--out", str(out)])
    assert code == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["passed"] and summary["meta"]["near_duplicate_min_psnr_db"] == sh.NEAR_DUPLICATE_MIN_PSNR_DB
    md = (out / "summary.md").read_text()
    assert "**Result: PASS**" in md
    with open(out / "per_image.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and all(r["pixel_sha256"] for r in rows)

    clean_ds.add("test", "test", "stego", "image_201_js_9", structured_image(30) ^ np.uint8(4), 1, "201")
    clean_ds.write()
    assert tool.main(["--manifest_dir", str(clean_ds.manifest_dir), "--manifests", "train,val,test",
                      "--root", str(clean_ds.root), "--workers", "1", "--out", str(out)]) == 1


@pytest.mark.requires_dataset
def test_real_dataset_sample_pairs_are_valid():
    manifest_dir = sh.PROJECT_ROOT / "data" / "processed"
    if not (manifest_dir / "manifest_test.csv").is_file():
        pytest.skip("manifests not present locally")
    rows = sh.load_rows(manifest_dir, {"test": "test"})
    probe = rows[0].rel_path
    if not (sh.PROJECT_ROOT / probe).is_file():
        pytest.skip("dataset images not present locally")
    wanted = {r.cover_id for r in rows if r.label == 0}
    wanted = sorted(wanted)[:3]
    sample = [r for r in rows if r.cover_id in wanted]
    records = sh.scan(sample)
    stego = [r for r in records if r["label"] == 1]
    assert stego and all(r["pair_status"] == "ok" for r in stego)
    assert all(r["readable"] for r in records)
