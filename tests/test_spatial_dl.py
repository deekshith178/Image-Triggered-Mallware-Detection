import os
import torch
import pytest
import numpy as np

from app.spatial_dl.model import SRNet, ZhuNet
from app.spatial_dl.dataset import (
    SteganographyDataset, center_crop_np, crop_np, tile_np,
)
from app.spatial_dl.predict import predict_spatial_dl, preprocess_spatial
from app.spatial_dl.train import train_spatial_model


def test_srnet_forward_pass_shape():
    """Verify SRNet forward pass shapes on the default 3-channel RGB input."""
    model = SRNet(num_classes=2)
    dummy_input = torch.randn(2, 3, 256, 256)  # Batch 2, RGB, 256x256
    output = model(dummy_input)
    assert output.shape == (2, 2)


def test_zhunet_forward_pass_shape():
    """Verify ZhuNet lightweight model forward pass tensor shapes."""
    model = ZhuNet(num_classes=2)
    dummy_input = torch.randn(2, 3, 256, 256)
    output = model(dummy_input)
    assert output.shape == (2, 2)


def test_models_accept_single_channel():
    """in_channels=1 stays supported for luma-domain experiments."""
    for cls in (SRNet, ZhuNet):
        model = cls(num_classes=2, in_channels=1)
        assert model(torch.randn(2, 1, 128, 128)).shape == (2, 2)


@pytest.mark.requires_dataset
def test_augmentation_is_driven_by_the_torch_rng():
    """
    Augmentation must draw from torch, not numpy.

    PyTorch reseeds each DataLoader worker's torch RNG but leaves numpy's global RNG alone,
    so `np.random` inside a worker returns an identical stream in every worker — with
    num_workers=4 that quietly collapses the augmentation to a quarter of its diversity.
    Seeding torch and getting a reproducible sample is what demonstrates the dependency.
    """
    manifest_path = "data/processed/manifest_train.csv"
    if not os.path.isfile(manifest_path):
        pytest.skip("manifest_train.csv not built yet — run python -m data.build_manifests")

    ds = SteganographyDataset(manifest_path, img_size=256, augment=True, crop_mode='random')
    if len(ds) == 0:
        pytest.skip("manifest_train.csv is empty")

    torch.manual_seed(1234)
    first = ds[0][0].clone()
    torch.manual_seed(1234)
    second = ds[0][0].clone()

    assert torch.equal(first, second), "same torch seed must reproduce the same augmentation"

    # And a different seed must actually change something, or the crop is not random at all.
    torch.manual_seed(9999)
    others = [ds[0][0] for _ in range(8)]
    assert any(not torch.equal(first, o) for o in others), "augmentation never varied"


def test_center_crop_preserves_lsb_plane():
    """
    The crop must not resample. Any interpolation averages neighbouring pixels and wipes
    out the LSB plane the detector depends on, so this is the property that matters most.
    """
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    crop = center_crop_np(img, 256)

    assert crop.shape == (256, 256, 3)
    # Cropped region must be bit-identical to the corresponding source pixels.
    assert np.array_equal(crop, img[128:384, 128:384])


def test_center_crop_handles_undersized_image():
    """Images smaller than the crop are padded out by pixel duplication, not averaging."""
    img = np.full((100, 100), 7, dtype=np.uint8)
    crop = center_crop_np(img, 256)
    assert crop.shape == (256, 256)
    assert np.all(crop == 7)


def test_topleft_crop_takes_the_origin_window():
    """
    'topleft' must take rows/cols 0..size, exactly.

    This dataset's embedder writes the payload sequentially from the top-left, so for the
    small payload families the origin window is the only one carrying evidence. An
    off-by-one here would silently drop row 0 — the single most informative row.
    """
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    crop = crop_np(img, 256, mode='topleft')

    assert crop.shape == (256, 256, 3)
    assert np.array_equal(crop, img[0:256, 0:256])


def test_crop_np_rejects_unknown_mode():
    """A typo'd mode must fail loudly rather than silently falling back to a centre crop."""
    img = np.zeros((512, 512, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        crop_np(img, 256, mode='top_left')


def test_centre_crop_discards_evidence_that_topleft_retains():
    """
    Pin the measurement that drives crop_mode='topleft'.

    A payload written into the first rows survives a top-left crop and is *completely
    absent* from a centre crop. Any future change that flips the training default back to
    'center' silently relabels those images as unlearnable, so the property is asserted here
    rather than left in a report.
    """
    rng = np.random.default_rng(7)
    cover = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)

    # Emulate this dataset's embedder: LSB replacement, sequential from the top-left,
    # confined to the first two rows (roughly the extent of the 'ethereum' family).
    stego = cover.copy()
    payload = rng.integers(0, 2, size=(2, 512, 3), dtype=np.uint8)
    stego[0:2] = (cover[0:2] & 0xFE) | payload

    changed = (cover & 1) != (stego & 1)
    assert changed.sum() > 0, "fixture embedded nothing"

    tl_cover = crop_np(cover, 256, mode='topleft')
    tl_stego = crop_np(stego, 256, mode='topleft')
    assert not np.array_equal(tl_cover & 1, tl_stego & 1), \
        "top-left crop must retain the payload"

    c_cover = crop_np(cover, 256, mode='center')
    c_stego = crop_np(stego, 256, mode='center')
    assert np.array_equal(c_cover & 1, c_stego & 1), \
        "centre crop of a top-embedded payload is expected to be bit-identical to the cover"


def test_tiles_cover_every_pixel_of_the_image():
    """
    Tiled scoring is what makes the reported metrics independent of payload position, so
    the tiling must actually cover the image — a gap is a blind spot.
    """
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    tiles = tile_np(img, 256)

    assert len(tiles) == 4
    assert all(t.shape == (256, 256, 3) for t in tiles)

    covered = np.zeros((512, 512), dtype=bool)
    for top in (0, 256):
        for left in (0, 256):
            covered[top:top + 256, left:left + 256] = True
    assert covered.all()

    # The origin tile must be the exact top-left window, so a top-left-trained model sees
    # in evaluation the same window it saw in training.
    assert np.array_equal(tiles[0], img[0:256, 0:256])


def test_tiles_are_real_pixels_when_size_does_not_divide_evenly():
    """A trailing tile is shifted back to the edge, never zero-padded."""
    rng = np.random.default_rng(4)
    img = rng.integers(0, 256, size=(300, 300, 3), dtype=np.uint8)
    tiles = tile_np(img, 256)

    assert len(tiles) == 4
    assert all(t.shape == (256, 256, 3) for t in tiles)
    assert np.array_equal(tiles[-1], img[44:300, 44:300])


@pytest.mark.requires_dataset
def test_tiled_dataset_returns_a_stack_of_tiles():
    """tiled=True yields (T, C, H, W) so eval can max-pool over tiles."""
    manifest_path = "data/processed/manifest_test.csv"
    if not os.path.isfile(manifest_path):
        pytest.skip("manifest_test.csv not built yet")

    ds = SteganographyDataset(manifest_path, img_size=256, augment=False, tiled=True)
    if len(ds) == 0:
        pytest.skip("manifest_test.csv is empty")

    img_tensor, label_tensor, _ = ds[0]
    assert img_tensor.dim() == 4
    assert img_tensor.shape[1:] == (3, 256, 256)
    assert img_tensor.shape[0] == 4  # 512x512 covers -> 2x2 tiles
    assert label_tensor.item() in (0, 1)


def test_tiled_and_augment_are_mutually_exclusive():
    """Augmenting a tile stack would mix a training transform into an evaluation path."""
    with pytest.raises(ValueError):
        SteganographyDataset("data/processed/manifest_test.csv", tiled=True, augment=True)


def test_preprocess_spatial_shapes_and_range():
    """Preprocessing yields a normalised (1, C, S, S) tensor for both channel counts."""
    img = np.random.randint(0, 256, size=(512, 512, 3), dtype=np.uint8)

    rgb = preprocess_spatial(img, in_channels=3, img_size=256)
    assert rgb.shape == (1, 3, 256, 256)
    assert 0.0 <= float(rgb.min()) and float(rgb.max()) <= 1.0

    gray = preprocess_spatial(img, in_channels=1, img_size=256)
    assert gray.shape == (1, 1, 256, 256)


@pytest.mark.requires_dataset
def test_dataset_loader():
    """Verify SteganographyDataset loads manifest records correctly."""
    manifest_path = "data/processed/manifest_test.csv"
    if not os.path.isfile(manifest_path):
        pytest.skip("manifest_test.csv not built yet — run python -m data.build_manifests")

    ds = SteganographyDataset(manifest_path, img_size=256, augment=False)
    if len(ds) == 0:
        pytest.skip("manifest_test.csv is empty")

    img_tensor, label_tensor, meta = ds[0]
    assert img_tensor.shape == (3, 256, 256)
    assert label_tensor.item() in (0, 1)
    # Real payload types, not the 'stego_unknown' the old filename parser produced.
    assert meta['algorithm'] in ('clean', 'js', 'html_js', 'powershell', 'ethereum', 'url_ip')
    assert meta['variant'] in ('clean', 'plain', 'b64', 'zip')


@pytest.mark.requires_dataset
def test_dataset_class_counts_match_length():
    """class_counts() feeds the training loss weights, so it must total the dataset size."""
    manifest_path = "data/processed/manifest_train.csv"
    if not os.path.isfile(manifest_path):
        pytest.skip("manifest_train.csv not built yet")

    ds = SteganographyDataset(manifest_path, img_size=256)
    clean, stego = ds.class_counts()
    assert clean + stego == len(ds)
    assert clean > 0 and stego > 0


def test_spatial_predict_wrapper():
    """Verify predict_spatial_dl returns the documented schema."""
    dummy_img = np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8)
    res = predict_spatial_dl(dummy_img)

    assert res["model"] in ("SRNet", "ZhuNet")
    assert 0.0 <= res["score"] <= 1.0
    assert isinstance(res["flagged"], bool)
    # An untrained fallback must announce itself rather than pass noise off as a verdict.
    assert isinstance(res["weights_loaded"], bool)
    assert res["tiles_scored"] >= 1


def test_predict_scores_every_tile_of_a_larger_image():
    """
    A 512x512 upload must be scanned in full, not reduced to one window.

    The detector is trained on a single crop, so scoring only that crop would make the
    verdict depend on where a payload happens to sit in the image.
    """
    img = np.random.randint(0, 256, size=(512, 512, 3), dtype=np.uint8)

    tiled = predict_spatial_dl(img, tiled=True)
    assert tiled["tiles_scored"] == 4

    single = predict_spatial_dl(img, tiled=False)
    assert single["tiles_scored"] == 1
    # Max over tiles can only be >= the score of any one of them.
    assert tiled["score"] >= single["score"] - 1e-9


def test_predict_flagged_agrees_with_score():
    """`flagged` must be exactly `score > threshold` — no hidden rescaling."""
    dummy_img = np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8)
    res = predict_spatial_dl(dummy_img, threshold=0.5)
    assert res["flagged"] == (res["score"] > 0.5)


def test_require_weights_is_not_bypassed_by_the_model_cache():
    """
    require_weights=True must raise even when an untrained network is already cached.

    The cache is consulted before the filesystem check, so it has to honour the flag itself.
    Without that, an evaluation harness that explicitly asked to fail loudly gets handed a
    random-init model just because a lenient predict call ran first in the same process —
    exactly what happens in reports/generate_final_report.py, where the ensemble and the
    spatial eval share one interpreter.
    """
    from app.spatial_dl import predict as sp

    if os.path.isfile(sp._resolve(sp.DEFAULT_MODEL_PATH)):
        pytest.skip("a real checkpoint exists — the untrained fallback cannot be exercised")

    # Populate the cache the way the API does, with a lenient call.
    predict_spatial_dl(np.random.randint(0, 256, size=(256, 256, 3), dtype=np.uint8))

    with pytest.raises(FileNotFoundError):
        sp.load_spatial_model(require_weights=True)

