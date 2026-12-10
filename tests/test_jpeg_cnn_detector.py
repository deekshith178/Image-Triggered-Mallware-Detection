"""
app/jpeg_dl/cnn_detector.py: checkpoint round trip through the restricted loader, scoring of a
real JPEG, scope notes, the 512 px requirement and refusal of unusable files. The network is
randomly initialised (the trained weights come from the Colab notebook).
"""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from app.checkpoints import CheckpointLoadError, load_checkpoint
from app.jpeg_dl import cnn_detector as cnn

META = {"dataset": "synthetic", "by_quality": {"75": {"stego_line": 0.9, "clean_line": 0.2, "threshold": 0.5},
                                              "90": {"stego_line": 0.95, "clean_line": 0.1, "threshold": 0.6}},
        "test_summary": {"auc": 0.5}}


def picture(seed=0, size=512):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    base = 120 + 50 * np.sin(x / 9.0 + seed) * np.cos(y / 11.0) + rng.normal(0, 6, (size, size))
    return np.clip(np.stack([base, base * 0.9, base * 1.1], -1), 0, 255).astype(np.uint8)


def jpeg(arr, quality=90, subsampling=0):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality, subsampling=subsampling)
    return buf.getvalue()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("cnn") / "m.pt"
    data = jpeg(picture(1))
    net = cnn.build_model(pretrained=False)
    cnn.save_checkpoint(path, net, META, reference=[(data, 0.123)])
    return path, net, data


def test_checkpoint_is_plain_data_and_round_trips(checkpoint):
    path, net, data = checkpoint
    raw = load_checkpoint(str(path))                         # weights_only: plain tensors and python types
    assert raw["format"] == 1 and raw["arch"] == "efficientnet_b0" and raw["classes"] == list(cnn.CLASSES)
    assert raw["reference"][0]["data"].dtype == torch.uint8 and bytes(raw["reference"][0]["data"].numpy()) == data
    model = cnn.load_model(path)
    assert len(model.sha256) == 64 and model.qualities == [75, 90] and cnn.load_model(path) is model   # cached
    assert model.group_for(90) == ("90", True) and model.group_for(95) == ("90", False)
    assert model.threshold_for(75) == 0.5 and model.threshold_for(80) == 0.5


def test_predict_matches_a_direct_forward_pass(checkpoint):
    path, net, data = checkpoint
    res = cnn.predict_jpeg_cnn(data, str(path))
    rgb, facts = cnn.jpeg_facts(data)
    net.eval()
    with torch.no_grad():
        p = torch.softmax(net(cnn.normalise_batch(torch.from_numpy(rgb)[None])), 1)[0]
    assert res["score"] == pytest.approx(float(1 - p[0]), abs=1e-4)
    assert sum(res["class_probabilities"].values()) == pytest.approx(1.0, abs=1e-3)
    assert res["jpeg_quality"] == 90 and res["quality_exact"] and res["quality_in_training_range"]
    assert res["color_mode"] == "RGB" and (res["width"], res["height"]) == (512, 512)
    assert res["sampling"] == "1x1/1x1/1x1" and res["parameter_group"] == "90" and res["threshold"] == 0.6
    assert res["notes"] == [] and res["flagged_at_validation_threshold"] in (True, False)
    assert cnn.predict_jpeg_cnn(data, str(path))["score"] == res["score"]                  # deterministic


def test_scope_notes_and_refusals(checkpoint, tmp_path):
    path, _, _ = checkpoint
    res = cnn.predict_jpeg_cnn(jpeg(picture(2), quality=80, subsampling=2), str(path))
    assert not res["quality_in_training_range"] and res["parameter_group"] == "75"
    assert any("quality 80" in n for n in res["notes"]) and any("chroma sampling" in n for n in res["notes"])
    with pytest.raises(ValueError, match="512x512"):
        cnn.predict_jpeg_cnn(jpeg(picture(3, size=256)), str(path))
    png = io.BytesIO()
    Image.fromarray(picture(4)).save(png, format="PNG")
    with pytest.raises(ValueError, match="not a JPEG"):
        cnn.predict_jpeg_cnn(png.getvalue(), str(path))
    f = tmp_path / "x.jpg"
    f.write_bytes(jpeg(picture(5)))
    assert cnn.predict_jpeg_cnn(str(f), str(path))["jpeg_quality"] == 90        # a path works as well as bytes


def test_v2_checkpoint_full_resolution_stem_and_averaged_views(tmp_path):
    torch.manual_seed(0)
    net = cnn.build_model(pretrained=False, stem_stride=1)
    assert net.features[0][0].stride == (1, 1)
    path = tmp_path / "v2.pt"
    cnn.save_checkpoint(path, net, META, variant="b0", stem_stride=1, tta=4)
    raw = load_checkpoint(str(path))
    assert raw["format"] == 2 and raw["options"] == {"stem_stride": 1, "tta": 4}
    data = jpeg(picture(6))
    res = cnn.predict_jpeg_cnn(data, str(path))
    rgb = torch.from_numpy(cnn.jpeg_facts(data)[0].copy())[None]
    net.eval()
    with torch.no_grad():
        views = [torch.softmax(net(cnn.normalise_batch(torch.rot90(rgb, k, dims=(1, 2)))), 1)[0] for k in range(4)]
    assert res["score"] == pytest.approx(float(1 - torch.stack(views).mean(0)[0]), abs=1e-4)
    assert res["model"] == "EfficientNet-B0 (4-class, stego score = 1 - P(cover); full-resolution stem; 4 views averaged)"
    v8 = cnn.tta_view(rgb, 5)                                     # turned once, then mirrored
    assert torch.equal(v8, torch.flip(torch.rot90(rgb, 1, dims=(1, 2)), dims=(2,)))
    with pytest.raises(ValueError, match="unsupported options"):
        cnn.save_checkpoint(tmp_path / "x.pt", net, META, tta=3)


def test_wrong_files_are_rejected(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"format": 3, "arch": "efficientnet_b0", "classes": list(cnn.CLASSES), "state_dict": {}, "meta": {}}, bad)
    with pytest.raises(ValueError, match="format"):
        cnn.CnnModel(load_checkpoint(str(bad)))
    odd = tmp_path / "odd.pt"
    torch.save({"format": 2, "arch": "efficientnet_b0", "classes": list(cnn.CLASSES), "options": {"tta": 3},
                "state_dict": {}, "meta": {}}, odd)
    with pytest.raises(ValueError, match="options"):
        cnn.CnnModel(load_checkpoint(str(odd)))
    other = tmp_path / "other.pt"
    torch.save({"format": 1, "arch": "resnet", "classes": list(cnn.CLASSES), "state_dict": {}, "meta": {}}, other)
    with pytest.raises(ValueError, match="architecture"):
        cnn.CnnModel(load_checkpoint(str(other)))
    junk = tmp_path / "junk.pt"
    junk.write_bytes(b"not a checkpoint")
    with pytest.raises(CheckpointLoadError):
        cnn.load_model(junk)
