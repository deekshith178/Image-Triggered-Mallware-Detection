"""
EfficientNet JPEG steganalysis detector, trained on ALASKA2 by
StegoShield_Colab_JPEG_CNN_alaska2.ipynb (v1) or StegoShield_Kaggle_JPEG_CNN_alaska2_v2.ipynb (v2);
both embed this file verbatim.

The network looks at the decoded 512 x 512 RGB pixels of a JPEG (libjpeg through Pillow) and
outputs 4 classes: cover, JMiPOD, JUNIWARD, UERD. The stego score is 1 - P(cover). It is an
uncalibrated network output, not a probability of hidden data.

Checkpoint (plain tensors and python types only, so the restricted loader in app/checkpoints.py
accepts it):

    {"format": 1 or 2, "arch": "efficientnet_b0" | "efficientnet_b2", "classes": [...],
     "options": {"stem_stride": 1 | 2, "tta": 1 | 2 | 4 | 8},     # format 2 only
     "state_dict": {...},
     "meta": {...JSON-style dict: scope, per-quality lines, validation / test / independent
              results, training provenance...},
     "reference": [{"data": uint8 tensor (a JPEG file), "score": float}, ...]}

Format 1 (v1) is a stock EfficientNet-B0 scoring one view. Format 2 adds "options":
  * stem_stride 1 removes the stride of the first convolution, so the network keeps full
    resolution in its first layers instead of halving the image straight away; that is where the
    embedding noise is (about 4x the compute);
  * tta n averages the class probabilities over n views: rotations by 0/90/180/270 degrees, then
    the same mirrored (the network was trained with these turns and flips).

`meta["by_quality"][<QF>]` holds that quality's decision lines ("stego_line", "clean_line") and
its display threshold ("threshold"). Whether a score may decide a verdict is the decision
policy's business (app/ensemble/decision_policy.py); this module only scores.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

FORMATS = (1, 2)
ARCH = "efficientnet_b0"                                 # format 1 (v1)
ARCHS = {"efficientnet_b0": "b0", "efficientnet_b2": "b2"}
STEM_STRIDES = (1, 2)
TTA_VIEWS = (1, 2, 4, 8)
CLASSES = ("cover", "JMiPOD", "JUNIWARD", "UERD")
SIDE = 512
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
_CACHE: Dict[Tuple[str, float], "CnnModel"] = {}
_LOCK = threading.Lock()


def build_model(pretrained: bool = False, variant: str = "b0", stem_stride: int = 2):
    """torchvision EfficientNet-B0/B2 with a 4-class head. `pretrained` downloads ImageNet weights.
    stem_stride=1 keeps full resolution in the first layers (the weights are the same shape)."""
    import torch.nn as nn
    from torchvision import models as tvm
    if variant not in ("b0", "b2"):
        raise ValueError(f"unsupported EfficientNet variant {variant!r}")
    if stem_stride not in STEM_STRIDES:
        raise ValueError(f"unsupported stem stride {stem_stride!r}")
    weights = getattr(tvm, f"EfficientNet_{variant.upper()}_Weights").IMAGENET1K_V1 if pretrained else None
    model = getattr(tvm, f"efficientnet_{variant}")(weights=weights)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, len(CLASSES)))
    model.features[0][0].stride = (stem_stride, stem_stride)
    for m in model.modules():          # in-place SiLU hit "CUDA error: misaligned address" on Kaggle (fp16, 2 GPUs)
        if isinstance(m, nn.SiLU):
            m.inplace = False
    return model


def tta_view(x_uint8, k: int):
    """View k of a uint8 batch (N, H, W, 3): turned k % 4 times by 90 degrees, mirrored if k >= 4."""
    import torch
    x = torch.rot90(x_uint8, k % 4, dims=(1, 2))
    return torch.flip(x, dims=(2,)) if k >= 4 else x


def class_probabilities(net, x_uint8, tta: int = 1):
    """Class probabilities (N, 4) of a uint8 batch (N, H, W, 3), averaged over `tta` views, in float32.
    The training notebook and the service both score through this function."""
    import torch
    n = x_uint8.shape[0]
    views = torch.cat([tta_view(x_uint8, k) for k in range(tta)]) if tta > 1 else x_uint8
    p = torch.softmax(net(normalise_batch(views)).float(), dim=1)
    return p.view(tta, n, -1).mean(0) if tta > 1 else p


def normalise_batch(x_uint8):
    """uint8 tensor (N, H, W, 3) -> normalised float tensor (N, 3, H, W)."""
    import torch
    x = x_uint8.permute(0, 3, 1, 2).contiguous().float() / 255.0      # plain NCHW layout
    mean = torch.tensor(MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def jpeg_facts(source) -> Tuple[np.ndarray, Dict]:
    """Decoded RGB pixels (uint8) and the JPEG facts the scope check needs."""
    from app.jpeg_dl.dctr import estimate_quality
    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else open(source, "rb")
    with stream, Image.open(stream) as img:
        if (img.format or "").upper() != "JPEG":
            raise ValueError(f"not a JPEG file (format {img.format})")
        tables = getattr(img, "quantization", None) or {}
        if 0 not in tables:
            raise ValueError("JPEG has no luma quantisation table")
        quality, exact = estimate_quality(tables[0])
        sampling = "/".join(f"{h}x{v}" for _, h, v, _ in img.layer) if getattr(img, "layer", None) else None
        facts = {"mode": img.mode, "width": img.size[0], "height": img.size[1], "quality": quality,
                 "quality_exact": exact, "sampling": sampling,
                 "progressive": bool(img.info.get("progressive") or img.info.get("progression"))}
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return rgb, facts


class CnnModel:
    def __init__(self, checkpoint: dict, sha256: Optional[str] = None):
        import torch
        fmt = checkpoint.get("format")
        if fmt not in FORMATS:
            raise ValueError(f"unsupported JPEG CNN checkpoint format {fmt!r}")
        if checkpoint.get("arch") not in (ARCHS if fmt == 2 else (ARCH,)):
            raise ValueError(f"unsupported architecture {checkpoint.get('arch')!r}")
        options = dict(checkpoint.get("options") or {}) if fmt == 2 else {}
        self.stem_stride = options.get("stem_stride", 2)
        self.tta = options.get("tta", 1)
        if self.stem_stride not in STEM_STRIDES or self.tta not in TTA_VIEWS:
            raise ValueError(f"unsupported options {options!r}")
        self.variant = ARCHS[checkpoint["arch"]]
        if tuple(checkpoint.get("classes", ())) != CLASSES:
            raise ValueError(f"unexpected classes {checkpoint.get('classes')!r}")
        self.meta = dict(checkpoint.get("meta") or {})
        self.reference = list(checkpoint.get("reference") or [])
        self.sha256 = sha256
        self.net = build_model(pretrained=False, variant=self.variant, stem_stride=self.stem_stride)
        self.net.load_state_dict(checkpoint["state_dict"], strict=True)
        self.net.eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.by_quality = {str(k): dict(v) for k, v in (self.meta.get("by_quality") or {}).items()}
        self.qualities = sorted(int(q) for q in self.by_quality)
        self._torch = torch

    @property
    def description(self) -> str:
        extra = (["full-resolution stem"] if self.stem_stride == 1 else []) + \
                ([f"{self.tta} views averaged"] if self.tta > 1 else [])
        return (f"EfficientNet-{self.variant.upper()} (4-class, stego score = 1 - P(cover)"
                + "".join(f"; {e}" for e in extra) + ")")

    def group_for(self, quality: int) -> Tuple[str, bool]:
        """Quality group used for the display threshold and whether that quality was trained on."""
        if str(quality) in self.by_quality:
            return str(quality), True
        if not self.qualities:
            return "all", False
        return str(min(self.qualities, key=lambda q: (abs(q - quality), q))), False

    def threshold_for(self, quality: int) -> Optional[float]:
        group, _ = self.group_for(quality)
        t = self.by_quality.get(group, {}).get("threshold")
        return None if t is None else float(t)

    def score_rgb(self, rgb: np.ndarray) -> Tuple[float, list]:
        """(stego score, class probabilities) of one decoded RGB image."""
        torch = self._torch
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected an RGB image, got shape {rgb.shape}")
        x = torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True))[None]       # writable copy
        with torch.inference_mode():
            p = class_probabilities(self.net, x, self.tta)[0]
        return float(1.0 - p[0]), [float(v) for v in p]


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(path) -> CnnModel:
    """Load (cached by path and modification time) with the restricted checkpoint loader."""
    from app.checkpoints import load_checkpoint
    key = (os.path.abspath(path), os.path.getmtime(path))
    with _LOCK:
        if key not in _CACHE:
            model = CnnModel(load_checkpoint(str(path)), sha256=_sha256(path))
            _CACHE.clear()
            _CACHE[key] = model
        return _CACHE[key]


def save_checkpoint(path, net, meta: Dict, reference=(), variant: str = "b0", stem_stride: int = 2,
                    tta: int = 1) -> None:
    """Write a checkpoint the service loads. `reference` = [(jpeg_bytes, score), ...].
    A stock B0 scoring one view is written as format 1 (what v1 wrote), anything else as format 2."""
    import json
    import torch
    if stem_stride not in STEM_STRIDES or tta not in TTA_VIEWS or variant not in ("b0", "b2"):
        raise ValueError(f"unsupported options variant={variant!r} stem_stride={stem_stride!r} tta={tta!r}")
    net = getattr(net, "module", net)                            # unwrap DataParallel
    plain = json.loads(json.dumps(meta, default=float))          # python types only
    v1 = (variant, stem_stride, tta) == ("b0", 2, 1)
    ckpt = {"format": 1 if v1 else 2, "arch": f"efficientnet_{variant}", "classes": list(CLASSES),
            **({} if v1 else {"options": {"stem_stride": stem_stride, "tta": tta}}),
            "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "meta": plain,
            "reference": [{"data": torch.frombuffer(bytearray(b), dtype=torch.uint8).clone(), "score": float(s)}
                          for b, s in reference]}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(ckpt, path)


def predict_jpeg_cnn(source, model_path) -> Dict:
    """Score one JPEG (bytes or path). Raises ValueError for unusable input."""
    model = load_model(model_path)
    rgb, facts = jpeg_facts(source)
    if rgb.shape[:2] != (SIDE, SIDE):
        # The network was trained on 512 x 512 images only. Scoring is refused instead of
        # resizing, because resampling would erase the signal the network looks for.
        raise ValueError(f"the JPEG CNN scores {SIDE}x{SIDE} images only (this one is "
                         f"{rgb.shape[1]}x{rgb.shape[0]})")
    score, probs = model.score_rgb(rgb)
    quality = facts["quality"]
    group, in_range = model.group_for(quality)
    threshold = model.threshold_for(quality)
    notes = []
    if not facts["quality_exact"]:
        notes.append(f"quantisation tables are not the standard IJG tables; quality estimated as {quality}")
    if not in_range:
        notes.append(f"JPEG quality {quality} was not in training (trained on "
                     f"{', '.join(str(q) for q in model.qualities)}); the score is unvalidated")
    if facts["sampling"] != "1x1/1x1/1x1":
        notes.append(f"chroma sampling {facts['sampling']} differs from the training images (4:4:4); "
                     "the score is unvalidated")
    return {
        "model": model.description,
        "score": round(score, 4),
        "threshold": None if threshold is None else round(threshold, 4),
        "flagged_at_validation_threshold": None if threshold is None else bool(round(score, 4) >= threshold),
        "class_probabilities": {c: round(p, 4) for c, p in zip(CLASSES, probs)},
        "jpeg_quality": quality,
        "quality_exact": facts["quality_exact"],
        "quality_in_training_range": in_range,
        "color_mode": facts["mode"],
        "width": facts["width"],
        "height": facts["height"],
        "sampling": facts["sampling"],
        "parameter_group": group,
        "model_sha256": model.sha256,
        "trained_on": model.meta.get("dataset"),
        "embedding_methods": list(CLASSES[1:]),
        "test_summary": model.meta.get("test_summary"),
        "notes": notes,
    }
