"""
JPEGNet's optional fixed high-pass front end (app/jpeg_dl/model.py) and its checkpoint flag
(app/jpeg_dl/predict.py). Untrained weights: plumbing and invariants only.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from app.jpeg_dl import predict as jp
from app.jpeg_dl.model import N_HIGH_PASS, JPEGNet, _high_pass_kernels


def test_kernels_are_high_pass_and_normalised():
    k = _high_pass_kernels()
    assert k.shape == (N_HIGH_PASS, 5, 5)
    assert np.allclose(k.sum(axis=(1, 2)), 0, atol=1e-6)        # no response to flat areas
    assert np.allclose(np.abs(k).sum(axis=(1, 2)), 1)


@pytest.mark.parametrize("highpass", [False, True])
def test_forward_shapes(highpass):
    m = JPEGNet(highpass=highpass).eval()
    assert m(torch.rand(2, 1, 256, 256)).shape == (2, 2)
    assert m.highpass is highpass and (m.hp is not None) is highpass


def test_flat_image_gives_zero_high_pass_response():
    m = JPEGNet(highpass=True).eval()
    with torch.no_grad():
        out = m.hp(torch.full((1, 1, 32, 32), 0.4))
    assert torch.allclose(out[..., 4:-4, 4:-4], torch.zeros(1), atol=1e-6)


def test_high_pass_weights_stay_fixed_during_training():
    torch.manual_seed(0)
    m = JPEGNet(highpass=True)
    before = m.hp.weight.detach().clone()
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    loss = torch.nn.functional.cross_entropy(m(torch.rand(4, 1, 64, 64)), torch.tensor([0, 1, 0, 1]))
    loss.backward()
    opt.step()
    assert torch.equal(before, m.hp.weight)
    assert not any(p is m.hp.weight for g in opt.param_groups for p in g["params"])


def test_default_is_unchanged_for_old_checkpoints():
    old = JPEGNet()
    assert old.highpass is False and old.conv1.in_channels == 1
    assert "hp.weight" not in old.state_dict()
    assert JPEGNet(highpass=True).conv1.in_channels == N_HIGH_PASS


@pytest.mark.parametrize("highpass", [False, True, None])
def test_predict_loads_checkpoints_with_and_without_the_flag(tmp_path, highpass):
    torch.manual_seed(1)
    net = JPEGNet(highpass=bool(highpass))
    ckpt = {"model_state_dict": net.state_dict(), "in_channels": 1, "img_size": 256}
    if highpass is not None:                                   # None: a checkpoint without the key
        ckpt["highpass"] = highpass
    path = tmp_path / f"jpeg_{highpass}.pt"
    torch.save(ckpt, path)
    jp._JPEG_MODEL_CACHE.clear()
    model, _, loaded = jp.load_jpeg_model(str(path), device=torch.device("cpu"))
    assert loaded and model.highpass is bool(highpass)
    rng = np.random.default_rng(0)
    image = tmp_path / "x.jpg"
    Image.fromarray(rng.integers(0, 256, (300, 300), dtype=np.uint8), "L").save(image, quality=75)
    res = jp.predict_jpeg_dl(str(image), model_path=str(path))
    assert res["weights_loaded"] is True and 0.0 <= res["score"] <= 1.0
    jp._JPEG_MODEL_CACHE.clear()
