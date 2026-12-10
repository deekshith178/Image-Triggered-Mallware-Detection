"""Synthetic evidence tests; no checkpoint or real dataset required."""
import numpy as np
import pytest
import torch

from app.spatial_dl import predict as spatial
from app.spatial_dl.dataset import tile_windows_np
from app.ensemble import fusion


@pytest.fixture(autouse=True)
def _score_flat_synthetic_tiles(monkeypatch):
    """A one-pixel payload in an all-black cover leaves every tile near-uniform, which the
    near-uniform rule skips (tests/test_near_uniform_tiles.py). These tests check tile
    selection and geometry, so they score every tile."""
    monkeypatch.setattr(spatial, "NEAR_UNIFORM_MIN_FRACTION", None)


class LSBDetector(torch.nn.Module):
    in_channels = 3
    img_size = 256
    crop_mode = 'topleft'
    layer11 = torch.nn.Identity()

    def forward(self, x):
        evidence = ((x * 255).round().remainder(2)).sum(dim=(1, 2, 3))
        return torch.stack((torch.zeros_like(evidence), evidence), dim=1)


@pytest.mark.parametrize('position,expected', [((0, 0), (0, 0)), ((400, 400), (256, 256))])
def test_fusion_and_heatmap_follow_payload_tile(monkeypatch, tmp_path, position, expected):
    model = LSBDetector()
    loader = lambda *a, **kw: (model, torch.device('cpu'), True)
    monkeypatch.setattr(spatial, 'load_spatial_model', loader)
    monkeypatch.setattr(fusion, 'load_spatial_model', loader)
    monkeypatch.setattr(fusion, 'EXPLAIN_DIR', str(tmp_path))
    monkeypatch.setattr(fusion, 'analyze_classical', lambda image: {
        'consensus_verdict': 'CLEAN',
        'rs_analysis': {'method': 'rs_analysis', 'estimated_payload': 0, 'flagged': False},
    })
    captured = []

    def overlay(**kwargs):
        captured.append(kwargs)
        return kwargs['original_img_np'], 'test-overlay'

    monkeypatch.setattr(fusion, 'generate_gradcam_overlay', overlay)
    cover = np.zeros((512, 512, 3), dtype=np.uint8)
    stego = cover.copy()
    stego[position[0], position[1], :] = 1
    detector = fusion.EnsembleDetector()
    clean = detector.analyze(cover, 'clean')
    result = detector.analyze(stego, 'stego')
    branch = result['branch_results']['spatial_dl']
    assert branch['tiles_scored'] == 4
    assert result['confidence'] > clean['confidence']
    assert branch['score'] == spatial.predict_spatial_dl(stego)['score']
    bounds = branch['winning_tile']
    assert (bounds['top'], bounds['left']) == expected
    assert result['explanation']['tile'] == bounds
    top, left = expected
    np.testing.assert_array_equal(captured[-1]['original_img_np'], stego[top:top+256, left:left+256])
    torch.testing.assert_close(captured[-1]['input_tensor'], spatial._to_tensor(captured[-1]['original_img_np']))


def test_edge_tile_bounds_and_pixels_agree():
    image = np.arange(300 * 310, dtype=np.uint32).reshape(300, 310).astype(np.uint8)
    windows = tile_windows_np(image, 256)
    tile, bounds = windows[-1]
    assert (bounds['top'], bounds['left']) == (44, 54)
    np.testing.assert_array_equal(tile, image[44:300, 54:310])


def test_small_image_bounds_disclose_expansion():
    # 100x300 is enlarged to 256x300 and tiled, so both 300-px edges are scored (a single
    # centre crop at left=22 used to skip columns 0-21 and 278-299).
    windows = tile_windows_np(np.zeros((100, 300, 3), dtype=np.uint8), 256)
    assert all(tile.shape == (256, 256, 3) for tile, _ in windows)
    assert [b for _, b in windows] == [
        dict(top=0, left=0, height=256, width=256, coordinate_space='nearest_expanded'),
        dict(top=0, left=44, height=256, width=256, coordinate_space='nearest_expanded'),
    ]
