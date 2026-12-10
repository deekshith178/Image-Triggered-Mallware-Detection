"""
Regression tests for the live manifest builder (`data/build_manifests.py`).

These exist because the original parsers failed silently on the real archive:

* `detect_algorithm()` tested `startswith("js_")` against names of the form
  `image_00001_eth_0.png`, so **every** stego image was labelled `stego_unknown` and the
  per-payload-family breakdown the dataset supports was thrown away.
* `extract_cover_id()` returned the last `_`-separated field — `"0"` for
  `image_00001_eth_0` — so all 24,000 stego images shared about three cover IDs, and the
  clean/stego prefixes meant clean and stego IDs could never collide. That made the
  "zero cross-split leakage" check vacuously true: it compared keys from two disjoint
  namespaces and reported success.

Neither failure raised. Both produced a manifest that loaded fine and trained fine. The
tests below pin the two properties that would have caught them.
"""
import csv
import os

import numpy as np
import pytest
from PIL import Image

import data.build_manifests as bm


# --- Filename parsing -------------------------------------------------------------------

def test_stego_filename_parses_cover_and_payload():
    """The exact shape that used to yield ('0', 'stego_unknown')."""
    assert bm.parse_stego_filename("image_04001_eth_0.png") == ("04001", "ethereum")


@pytest.mark.parametrize("token,expected", [
    ("js", "js"),
    ("html", "html_js"),
    ("ps", "powershell"),
    ("eth", "ethereum"),
    ("url", "url_ip"),
])
def test_every_payload_token_in_the_archive_maps_to_a_real_family(token, expected):
    """These five tokens are the only ones present on disk; none may fall through."""
    cover_id, algorithm = bm.parse_stego_filename(f"image_00123_{token}_0.png")
    assert cover_id == "00123"
    assert algorithm == expected


def test_multiple_instances_of_one_payload_share_a_cover():
    """`image_04009_js_0` and `_js_1` are two payloads in the same cover, not two covers."""
    a = bm.parse_stego_filename("image_04009_js_0.png")
    b = bm.parse_stego_filename("image_04009_js_1.png")
    assert a == b == ("04009", "js")


def test_clean_filename_parses_cover():
    assert bm.parse_clean_filename("04001.png") == "04001"


def test_clean_and_stego_cover_ids_share_one_namespace():
    """
    This is the property that makes the leakage assertion mean something. Under the old
    parser a clean cover and its own stego derivatives could not produce equal IDs, so no
    overlap was detectable even in principle.
    """
    assert bm.parse_clean_filename("04001.png") == bm.parse_stego_filename("image_04001_eth_0.png")[0]


def test_unrecognised_filenames_are_reported_not_bucketed():
    """
    Returning None lets `build_records` surface the file in its skipped list. Defaulting to
    'unknown' is what hid the original bug for the whole dataset.
    """
    assert bm.parse_stego_filename("random_name.png") == (None, None)
    assert bm.parse_stego_filename("image_04001_eth.png") == (None, None)  # no instance index
    assert bm.parse_clean_filename("image_04001_eth_0.png") is None
    assert bm.parse_clean_filename("cover_01.png") is None


def test_unknown_payload_token_is_flagged_as_unmapped():
    """A new payload family must be visibly unmapped, not silently folded into an existing one."""
    _, algorithm = bm.parse_stego_filename("image_00001_zzz_0.png")
    assert algorithm == "unmapped_zzz"


# --- Payload measurement ----------------------------------------------------------------

def test_measure_payload_counts_changed_lsbs(tmp_path):
    """
    Under LSB replacement each embedded bit flips the host LSB with probability 1/2, so the
    payload is about twice the number of changed LSBs. Verified against an exact,
    hand-constructed flip count rather than an assumed embedding rate.
    """
    rng = np.random.default_rng(0)
    cover = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
    stego = cover.copy()

    flat = stego.reshape(-1)
    n_flips = 100
    flat[:n_flips] ^= 1  # flip exactly 100 LSBs

    cover_path = tmp_path / "cover.png"
    stego_path = tmp_path / "stego.png"
    Image.fromarray(cover).save(cover_path)
    Image.fromarray(stego).save(stego_path)

    res = bm.measure_payload(str(cover_path), str(stego_path))

    assert res["lsb_changed"] == n_flips
    assert res["payload_bpp"] == pytest.approx(2.0 * n_flips / cover.size, rel=1e-6)
    assert res["payload_bytes"] == pytest.approx(2.0 * n_flips / 8.0, rel=1e-6)


def test_measure_payload_declines_mismatched_shapes(tmp_path):
    """Comparing a cover to a differently-sized image must return None, not a bogus rate."""
    Image.fromarray(np.zeros((16, 16, 3), np.uint8)).save(tmp_path / "a.png")
    Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(tmp_path / "b.png")
    assert bm.measure_payload(str(tmp_path / "a.png"), str(tmp_path / "b.png")) is None


def test_measure_payload_on_identical_images_is_zero(tmp_path):
    img = np.random.default_rng(1).integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    Image.fromarray(img).save(tmp_path / "a.png")
    Image.fromarray(img).save(tmp_path / "b.png")

    res = bm.measure_payload(str(tmp_path / "a.png"), str(tmp_path / "b.png"))
    assert res["lsb_changed"] == 0
    assert res["payload_bpp"] == 0.0


# --- Record building --------------------------------------------------------------------

@pytest.fixture
def fake_archive(tmp_path, monkeypatch):
    """
    Build a miniature copy of the real archive layout:
        <root>/test/test/clean/00001.png
        <root>/test/test/stego/image_00001_eth_0.png
        <root>/test/test/stego_b64/image_00001_js_0.png

    PROJECT_ROOT is redirected too, so `_rel()` produces paths relative to this tree
    instead of a long ../.. chain back to the repository.
    """
    root = tmp_path / "archive"
    split = root / "test" / "test"
    for sub in ("clean", "stego", "stego_b64"):
        (split / sub).mkdir(parents=True)

    rng = np.random.default_rng(3)
    covers = ["00001", "00002"]
    for cover_id in covers:
        cover = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
        Image.fromarray(cover).save(split / "clean" / f"{cover_id}.png")

        stego = cover.copy()
        stego.reshape(-1)[:20] ^= 1
        Image.fromarray(stego).save(split / "stego" / f"image_{cover_id}_eth_0.png")
        Image.fromarray(stego).save(split / "stego_b64" / f"image_{cover_id}_js_0.png")

    monkeypatch.setattr(bm, "DATASET_ROOT", str(root))
    monkeypatch.setattr(bm, "PROJECT_ROOT", str(tmp_path))
    return root


def test_build_records_labels_and_variants(fake_archive):
    records, skipped = bm.build_records("test", "stego")

    assert not skipped
    assert len(records) == 4  # 2 clean + 2 stego

    clean = [r for r in records if r['label'] == 0]
    stego = [r for r in records if r['label'] == 1]

    assert {r['cover_id'] for r in clean} == {"00001", "00002"}
    assert {r['cover_id'] for r in stego} == {"00001", "00002"}
    assert {r['algorithm'] for r in stego} == {"ethereum"}
    assert {r['variant'] for r in clean} == {"clean"}
    assert {r['variant'] for r in stego} == {"plain"}
    assert all(r['algorithm'] == 'clean' for r in clean)


def test_mismatched_manifest_keeps_clean_rows(fake_archive):
    """
    Without clean rows a mismatched-set evaluation degenerates: accuracy collapses into
    TPR and AUC is undefined. That is exactly how the old evaluation artifacts came to
    report 100% detection alongside a 100% false-positive rate.
    """
    records, skipped = bm.build_records("test", "stego_b64")

    assert not skipped
    assert sum(1 for r in records if r['label'] == 0) == 2
    assert {r['variant'] for r in records if r['label'] == 1} == {"b64"}
    assert {r['algorithm'] for r in records if r['label'] == 1} == {"js"}


def test_build_records_paths_are_relative_and_portable(fake_archive):
    """
    Manifests previously stored absolute paths into a stale Downloads copy and only
    resolved because that copy still existed. Relative, forward-slash paths survive a move.
    """
    records, _ = bm.build_records("test", "stego")
    for r in records:
        assert not os.path.isabs(r['rel_path'])
        assert "\\" not in r['rel_path']
        assert os.path.isfile(os.path.join(bm.PROJECT_ROOT, r['rel_path']))


def test_build_records_measures_bpp_when_asked(fake_archive):
    """--compute-bpp must pair each stego image with its own cover, keyed by cover ID."""
    records, _ = bm.build_records("test", "stego", compute_bpp=True)
    stego = [r for r in records if r['label'] == 1]

    assert stego, "no stego rows built"
    for r in stego:
        assert r['lsb_changed'] == 20
        assert r['payload_bpp'] > 0


def test_build_records_surfaces_unparseable_files(fake_archive):
    """A file that matches no pattern lands in `skipped`, not in the manifest as 'unknown'."""
    bad = fake_archive / "test" / "test" / "stego" / "not_a_stego_name.png"
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(bad)

    records, skipped = bm.build_records("test", "stego")

    assert len(skipped) == 1
    assert "not_a_stego_name.png" in skipped[0]
    assert all("not_a_stego_name" not in r['rel_path'] for r in records)


def test_write_manifest_roundtrip(fake_archive, tmp_path):
    """The CSV header must carry every column the dataset and verifier read."""
    records, _ = bm.build_records("test", "stego")
    out = tmp_path / "manifest_test.csv"
    bm.write_manifest(records, str(out))

    with open(out, newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == len(records)
    assert set(rows[0]) == {'rel_path', 'label', 'algorithm', 'variant',
                            'payload_bpp', 'payload_bytes', 'lsb_changed', 'cover_id'}


# --- Consistency with the shipped archive, when it is present ---------------------------

@pytest.mark.requires_dataset
def test_real_archive_filenames_all_parse():
    """
    Guard against a payload family being added to the dataset without a mapping entry.
    Skips when the archive is absent (it is gitignored — 44,000 PNGs, kept local).
    """
    stego_dir = os.path.join(bm.DATASET_ROOT, "test", "test", "stego")
    if not os.path.isdir(stego_dir):
        pytest.skip("archive (1) not present locally")

    names = [f for f in os.listdir(stego_dir) if f.lower().endswith('.png')]
    assert names, "stego directory is empty"

    unparsed = [n for n in names if bm.parse_stego_filename(n)[0] is None]
    unmapped = sorted({bm.parse_stego_filename(n)[1] for n in names
                       if (bm.parse_stego_filename(n)[1] or "").startswith("unmapped_")})

    assert not unparsed, f"{len(unparsed)} filenames did not parse, e.g. {unparsed[:5]}"
    assert not unmapped, f"payload tokens with no mapping: {unmapped}"


@pytest.mark.requires_dataset
def test_real_archive_cover_ids_are_disjoint_across_splits():
    """
    Train/val/test cover ranges must not overlap. With the ID namespaces now shared, this
    is a real check rather than a comparison of two sets that cannot intersect.
    """
    ranges = {}
    for split in ("train", "val", "test"):
        clean_dir = os.path.join(bm.DATASET_ROOT, split, split, "clean")
        if not os.path.isdir(clean_dir):
            pytest.skip("archive (1) not present locally")
        ranges[split] = {bm.parse_clean_filename(f)
                         for f in os.listdir(clean_dir) if f.lower().endswith('.png')}
        ranges[split].discard(None)

    assert not ranges['train'] & ranges['val']
    assert not ranges['train'] & ranges['test']
    assert not ranges['val'] & ranges['test']
    # 4000 train + 2000 val + 2000 test, per archive (1)/dataset_information.csv.
    assert len(ranges['train'] | ranges['val'] | ranges['test']) == 8000
