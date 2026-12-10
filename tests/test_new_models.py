"""
New-model support: synthetic stego variants (app/spatial_dl/synth.py), the StegoLocator
(app/spatial_dl/locator.py), the report-only branches in the ensemble, and the Colab
models notebook generator (tools/build_colab_models_notebook.py).

Checkpoints here are untrained (random init): the tests check plumbing and invariants,
never detection quality.
"""

import base64
import io
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from app.ensemble import fusion
from app.ensemble.fusion import EnsembleDetector
from app.spatial_dl import locator as loc
from app.spatial_dl import synth
from app.spatial_dl.locator import StegoLocator, locate_payload, mask_metrics, predict_mask
from app.spatial_dl.model import SRNet
from app.threat.extract import extract_lsb_payload
from tests.test_sequential_lsb import SCRIPT, textured_cover

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN2 = os.path.join(PROJECT_ROOT, "models", "spatial_srnet.pt")


# --- Synthetic variants ------------------------------------------------------------------

@pytest.mark.parametrize("variant", synth.VARIANTS)
def test_variants_change_lsbs_only_and_report_masks(variant):
    rng = np.random.default_rng(0)
    cover = textured_cover(128, 128)
    stego, region, changed, info = synth.embed(cover, SCRIPT * 3, variant, rng)
    diff = np.abs(stego.astype(int) - cover.astype(int))
    assert diff.max() <= 1
    assert info["bits_changed"] > 0 and changed.sum() > 0
    assert not (changed & ~region).any()                    # changes only inside the region
    assert np.array_equal(diff.any(axis=2), changed)          # mask matches the pixels
    if variant != "lsb_match":
        assert ((stego ^ cover) & 0xFE).max() == 0             # replacement touches bit 0 only


def test_only_sequential_is_recoverable_by_the_extractor():
    rng = np.random.default_rng(1)
    cover = textured_cover(128, 128)
    found = {v: extract_lsb_payload(synth.embed(cover, SCRIPT, v, rng)[0])["found"] for v in synth.VARIANTS}
    assert found["sequential"] is True
    assert not any(found[v] for v in ("offset", "scattered", "lsb_match", "encrypted"))


def test_truncation_and_validation():
    rng = np.random.default_rng(2)
    small = textured_cover(16, 16)
    _, region, _, info = synth.embed(small, SCRIPT * 50, "sequential", rng)
    assert info["truncated"] and region.all()
    with pytest.raises(ValueError):
        synth.embed(small, SCRIPT, "nope", rng)
    with pytest.raises(ValueError):
        synth.embed(small.astype(np.float32), SCRIPT, "offset", rng)


def test_negative_generators():
    rng = np.random.default_rng(3)
    flat = synth.flat_tile(64, rng)
    assert flat.shape == (64, 64, 3) and len(np.unique(flat.reshape(-1, 3), axis=0)) == 1
    up = synth.upscaled_crop(textured_cover(64, 64), 64, rng, resample=Image.NEAREST)
    assert up.shape == (64, 64, 3)
    crop, top, left = synth.random_crop(textured_cover(64, 64), 32, rng, top_left_bias=1.0)
    assert (top, left) == (0, 0) and crop.shape == (32, 32, 3)


# --- StegoLocator ------------------------------------------------------------------------

def _save_locator(path):
    torch.manual_seed(0)
    model = StegoLocator()
    torch.save({"model_state_dict": model.state_dict(), "in_channels": 6, "threshold": 0.5,
                "epoch": 1, "best_val_iou": 0.0, "model_name": "stego_locator"}, path)
    return path


def _save_robust(path):
    torch.manual_seed(0)
    torch.save({"model_state_dict": SRNet(2, 3).state_dict(), "arch": "srnet", "in_channels": 3,
                "img_size": 256, "crop_mode": "topleft", "model_name": "srnet_robust"}, path)
    return path


@pytest.mark.parametrize("shape", [(64, 64), (100, 77), (17, 300)])
def test_predict_mask_matches_image_size(shape):
    mask = predict_mask(StegoLocator().eval(), textured_cover(*shape))
    assert mask.shape == shape and mask.dtype == bool


def test_large_images_are_tiled(monkeypatch):
    monkeypatch.setattr(loc, "MAX_SINGLE_PASS_PIXELS", 64 * 64)
    mask = predict_mask(StegoLocator().eval(), textured_cover(130, 140))
    assert mask.shape == (130, 140)


def test_locate_payload_output(tmp_path):
    out = locate_payload(textured_cover(64, 64), str(_save_locator(tmp_path / "loc.pt")))
    assert out["available"] and out["role"].startswith("report-only")
    assert 0.0 <= out["region_fraction"] <= 1.0
    if out["mask_png"]:
        raw = base64.b64decode(out["mask_png"].split(",", 1)[1])
        assert Image.open(io.BytesIO(raw)).size == (64, 64)


def test_mask_metrics():
    t = np.zeros((4, 4), bool); t[0] = True
    p = np.zeros((4, 4), bool); p[0, :2] = True
    m = mask_metrics(p, t)
    assert m == {"iou": 0.5, "precision": 1.0, "recall": 0.5}
    assert mask_metrics(np.zeros_like(t), np.zeros_like(t))["iou"] == 1.0


# --- Report-only branches -----------------------------------------------------------------

def test_not_installed_by_default():
    out = EnsembleDetector()._run_report_only(textured_cover(64, 64), False, [])
    assert out["spatial_dl_robust"]["installed"] is False
    assert out["stego_locator"]["installed"] is False


def test_jpeg_input_not_applicable(tmp_path):
    det = EnsembleDetector(robust_spatial_model_path=str(_save_robust(tmp_path / "r.pt")),
                           locator_model_path=str(_save_locator(tmp_path / "l.pt")))
    out = det._run_report_only(textured_cover(64, 64), True, [])
    assert all("JPEG" in b["reason"] for b in out.values())


def test_broken_locator_is_isolated(tmp_path):
    bad = tmp_path / "broken.pt"
    bad.write_bytes(b"not a checkpoint")
    warnings = []
    out = EnsembleDetector(locator_model_path=str(bad))._run_report_only(textured_cover(64, 64), False, warnings)
    assert out["stego_locator"]["available"] is False and "error" in out["stego_locator"]
    assert any("locator" in w for w in warnings)


@pytest.mark.skipif(not os.path.isfile(RUN2), reason="run2 checkpoint not present")
def test_new_models_never_change_the_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    image = synth.embed(textured_cover(256, 256), SCRIPT, "offset", np.random.default_rng(4))[0]
    base = EnsembleDetector(spatial_model_path=RUN2).analyze(image, "ro_base")
    extra = EnsembleDetector(spatial_model_path=RUN2,
                             robust_spatial_model_path=str(_save_robust(tmp_path / "r.pt")),
                             locator_model_path=str(_save_locator(tmp_path / "l.pt"))).analyze(image, "ro_extra")
    assert extra["report_only_models"]["spatial_dl_robust"]["available"] is True
    assert extra["report_only_models"]["stego_locator"]["available"] is True
    for key in ("verdict", "confidence", "fusion_weights"):
        assert extra[key] == base[key]
    assert extra["decision"]["verdict"] == base["decision"]["verdict"]
    assert {c["branch"] for c in extra["fusion"]["components"]} == {"classical", "spatial_dl", "jpeg_dl"}


# --- Colab models notebook ----------------------------------------------------------------

def test_models_notebook_is_current_and_compiles():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "build_models_nb", os.path.join(PROJECT_ROOT, "tools", "build_colab_models_notebook.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    built = mod.build()
    on_disk = json.load(open(os.path.join(PROJECT_ROOT, "StegoShield_Colab_Models.ipynb"), encoding="utf-8"))
    assert built == on_disk, "regenerate with python tools/build_colab_models_notebook.py"
    code = ["".join(c["source"]) for c in built["cells"] if c["cell_type"] == "code"]
    for i, src in enumerate(code):
        compile(src, f"cell{i}", "exec")
    embedded = next(src for src in code if src.startswith("SOURCES = "))
    sources = json.loads(embedded[len("SOURCES = "):embedded.index("\n\nSRC = ")])
    for rel, text in sources.items():
        with open(os.path.join(PROJECT_ROOT, rel), encoding="utf-8") as f:
            assert f.read() == text, f"{rel} in the notebook differs from the repository"


def test_existing_training_notebook_untouched_by_new_generator():
    with open(os.path.join(PROJECT_ROOT, "tools", "build_colab_models_notebook.py"), encoding="utf-8") as f:
        src = f.read()
    assert "StegoShield_Colab_TPU.ipynb" not in src.split('TARGET = ')[1].split("\n")[0]
    assert "spatial_srnet_robust.pt" in src and "'spatial_srnet.pt')" not in src.replace("RUN2_CHECKPOINT = DRIVE / 'models' / 'spatial_srnet.pt'", "")
