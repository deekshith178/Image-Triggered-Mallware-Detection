"""
Inference Module for JPEG Steganalysis (JPEGNet + DCT Histogram)

Evaluates DCT coefficient histograms and JPEGNet CNN scores on input images.

Same contract as the spatial branch: a missing checkpoint surfaces as
`weights_loaded: False` rather than quietly returning scores from a randomly-initialised
network, and the reported score is the raw softmax posterior with no hidden rescaling.
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from app.checkpoints import load_checkpoint
from app.jpeg_dl.model import JPEGNet
from app.jpeg_dl.dct_histogram import analyze_dct_histogram
from app.spatial_dl.dataset import center_crop_np

DEFAULT_MODEL_PATH = "models/jpeg_dl.pt"
DEFAULT_IMG_SIZE = 256

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

_JPEG_MODEL_CACHE = {}


def _resolve(path: str) -> str:
    if os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(PROJECT_ROOT, path))


def load_jpeg_model(model_path: str = DEFAULT_MODEL_PATH, device: torch.device = None,
                    require_weights: bool = False):
    """
    Load the trained JPEGNet checkpoint.

    Returns (model, device, weights_loaded). Set require_weights=True in evaluation paths
    to raise instead of silently instantiating an untrained network.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved = _resolve(model_path)
    cache_key = (resolved, str(device))
    cached = _JPEG_MODEL_CACHE.get(cache_key)
    if cached is not None:
        # The cache is consulted before the filesystem, so it has to respect require_weights
        # as well — otherwise an untrained net cached by an earlier predict_jpeg_dl() call is
        # returned to a caller that asked to fail loudly, and the guard is bypassed by call
        # order alone.
        if require_weights and not cached[2]:
            raise FileNotFoundError(
                f"No trained JPEG model at '{resolved}' (an untrained network was already "
                f"instantiated earlier in this process). Train one first:\n"
                f"  python -m app.jpeg_dl.train"
            )
        return cached

    if not os.path.isfile(resolved):
        if require_weights:
            raise FileNotFoundError(
                f"No trained JPEG model at '{resolved}'. Train one first:\n"
                f"  python -m app.jpeg_dl.train\n"
                f"Note: this requires a JPEG-domain manifest — see the module docstring."
            )
        model = JPEGNet(num_classes=2, in_channels=1).to(device)
        model.in_channels = 1
        model.img_size = DEFAULT_IMG_SIZE
        model.eval()
        result = (model, device, False)
        _JPEG_MODEL_CACHE[cache_key] = result
        return result

    checkpoint = load_checkpoint(resolved, map_location=device)
    in_channels = checkpoint.get('in_channels', 1)
    # Checkpoints written before the high-pass front end existed have no flag: default off.
    model = JPEGNet(num_classes=2, in_channels=in_channels,
                    highpass=bool(checkpoint.get('highpass', False))).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.img_size = checkpoint.get('img_size', DEFAULT_IMG_SIZE)
    model.eval()

    result = (model, device, True)
    _JPEG_MODEL_CACHE[cache_key] = result
    return result


def predict_jpeg_dl(image_input, model_path: str = DEFAULT_MODEL_PATH,
                    threshold: float = 0.5) -> dict:
    """
    Run JPEG domain steganography analysis (DCT histogram + JPEGNet CNN score).

    Args:
        image_input: File path (str), PIL Image, or numpy uint8 ndarray.
        model_path: Path to trained PyTorch JPEGNet model weights.

    Returns:
        dict: {
            "applicable": bool,
            "model": "JPEGNet",
            "score": float,          # P(stego) from the softmax, unmodified
            "flagged": bool,
            "weights_loaded": bool,  # False => score is noise from an untrained net
            "dct_histogram": dict
        }
    """
    dct_res = analyze_dct_histogram(image_input)
    model, device, weights_loaded = load_jpeg_model(model_path)
    img_size = getattr(model, 'img_size', DEFAULT_IMG_SIZE)

    # Follow the checkpoint's channel count. JPEGNet defaults to luma (DCT coefficients are
    # defined per-plane), but a checkpoint trained with in_channels=3 must be fed 3 channels
    # or the forward pass raises — the mode was previously hardcoded to 'L'.
    in_channels = getattr(model, 'in_channels', 1)
    mode = 'RGB' if in_channels == 3 else 'L'

    if isinstance(image_input, str):
        img = Image.open(image_input).convert(mode)
        is_jpeg = image_input.lower().endswith(('.jpg', '.jpeg'))
    elif isinstance(image_input, Image.Image):
        is_jpeg = (getattr(image_input, 'format', None) or 'PNG').upper() in ('JPEG', 'JPG')
        img = image_input.convert(mode)
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input).convert(mode)
        # A bare array carries no container format, so JPEG-ness is unknowable here.
        is_jpeg = False
    else:
        raise TypeError(f"Unsupported image_input type: {type(image_input)}")

    # Retain the JPEG branch's training-time centre crop explicitly. Spatial tiling is
    # not a validated JPEG preprocessing change; this PNG dataset cannot validate it.
    # Crop rather than resize: resampling averages neighbouring pixels and smears the
    # block structure JPEG steganalysis reads.
    img_np = center_crop_np(np.array(img, dtype=np.uint8), img_size)
    img_np = np.ascontiguousarray(img_np, dtype=np.float32) / 255.0

    if img_np.ndim == 2:
        tensor_img = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0)
    else:
        tensor_img = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    tensor_img = tensor_img.to(device)

    with torch.no_grad():
        probs = F.softmax(model(tensor_img), dim=1)
        score = float(probs[0, 1].item())

    # The score is the posterior. The previous version multiplied sub-threshold scores by
    # 0.25, which made `score` disagree with `flagged` and skewed the ensemble weighting.
    #
    # Threshold the *rounded* value so `jpegnet_flagged` is exactly `score > threshold` for
    # the score actually reported, rather than for a raw float the caller never sees.
    reported = round(score, 4)
    jpegnet_flagged = bool(reported > threshold)

    return {
        "applicable": is_jpeg,
        "model": "JPEGNet",
        "score": reported,
        "flagged": bool(jpegnet_flagged or dct_res['flagged']),
        "jpegnet_flagged": jpegnet_flagged,
        "weights_loaded": weights_loaded,
        "dct_histogram": dct_res
    }
