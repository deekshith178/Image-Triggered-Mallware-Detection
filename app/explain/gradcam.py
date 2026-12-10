"""
Grad-CAM Explainability Module (Selvaraju et al., 2017)

Computes Gradient-weighted Class Activation Mapping (Grad-CAM) heatmaps for the SRNet /
ZhuNet / JPEGNet CNN branches.

What a heatmap is - and is not
------------------------------
A Grad-CAM map shows which regions of *one input window* most increased the model's
stego score at one convolutional layer. It is an explanation of the **model's response**,
normalised per window so its colours are not comparable across images. It is **not**
evidence of where a hidden payload is stored: a weak or poorly trained model can attend to
texture, edges or padding, and LSB payloads are invisible at the resolution of a
downsampled feature map (SRNet's layer11 is 16x16 for a 256x256 input, i.e. one cell per
16x16 pixel block).
"""

import os
import io
import base64
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt


# Which layer to attribute against, per architecture. A Grad-CAM layer must still have a
# spatial (H, W) extent: anything after global pooling yields a single cell and therefore
# no localisation at all.
GRADCAM_LAYERS = {
    "SRNet": "layer11",
    "ZhuNet": "block2",
}

GRADCAM_TARGETS = ("logit", "logit_margin")

HEATMAP_CAVEAT = (
    "Grad-CAM shows which regions of the scored tile most raised the model's stego score. "
    "It explains the model's response, not where hidden data is stored, and its colours "
    "are normalised per tile, so they are not comparable across images."
)


class GradCAMUnsupported(RuntimeError):
    """The model / layer combination cannot produce a meaningful Grad-CAM map."""


def resolve_gradcam_layer(model: torch.nn.Module):
    """
    Return (layer_name, layer_module) for `model`, or raise GradCAMUnsupported.

    Lookup order: explicit `model.gradcam_layer` attribute (a layer name), the
    per-architecture registry above, then the SRNet convention `layer11`.
    """
    arch = type(model).__name__
    candidates = [getattr(model, "gradcam_layer", None), GRADCAM_LAYERS.get(arch), "layer11"]
    for name in candidates:
        if not isinstance(name, str):
            continue
        layer = getattr(model, name, None)
        if isinstance(layer, torch.nn.Module):
            return name, layer
    raise GradCAMUnsupported(f"{arch} has no registered convolutional layer for Grad-CAM")


class GradCAM:
    """
    Grad-CAM for PyTorch steganalysis models (SRNet / JPEGNet).

    Hooks are registered only for the duration of `generate_heatmap` and removed in a
    `finally`, because the spatial model is cached for the life of the process: hooks left
    behind would pile up on the shared model with every request and keep the last
    activations alive.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.last_logits = None
        self.raw_cam_max = 0.0
        self._handles = []

    def _register(self):
        if not self._handles:
            self._handles = [
                self.target_layer.register_forward_hook(self._save_activations),
                self.target_layer.register_full_backward_hook(self._save_gradients),
            ]

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def _save_activations(self, module, input, output):
        self.activations = output

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate_heatmap(self, input_tensor: torch.Tensor, target_class: int = 1,
                         target: str = "logit") -> np.ndarray:
        """
        Generate normalized Grad-CAM heatmap array (H, W) in range [0.0, 1.0].

        `target='logit'` attributes the raw logit of `target_class` (original behaviour).
        `target='logit_margin'` attributes logit[target_class] - logit[other] for a
        two-class head. For a two-class softmax P(stego) = sigmoid(margin), so the margin is
        the quantity whose increase actually raises the reported score; the raw logit alone
        ignores the competing class.
        """
        if target not in GRADCAM_TARGETS:
            raise ValueError(f"target must be one of {GRADCAM_TARGETS}, got {target!r}")

        self.model.eval()
        self.model.zero_grad()
        self.gradients = None
        self.activations = None
        self._register()
        try:
            with torch.enable_grad():
                logits = self.model(input_tensor)
                if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] <= target_class:
                    raise GradCAMUnsupported(
                        f"expected (1, num_classes) logits, got {tuple(logits.shape)}")
                if target == "logit_margin":
                    if logits.shape[1] != 2:
                        raise GradCAMUnsupported("logit_margin needs a two-class head")
                    score = logits[0, target_class] - logits[0, 1 - target_class]
                else:
                    score = logits[0, target_class]
                if not score.requires_grad:
                    raise GradCAMUnsupported("model output does not depend on trainable inputs")
                score.backward()
        finally:
            self.remove()

        self.last_logits = logits.detach().cpu()
        if self.activations is None or self.gradients is None:
            raise GradCAMUnsupported("target layer did not take part in the forward/backward pass")
        if self.activations.ndim != 4:
            raise GradCAMUnsupported(
                f"target layer output has shape {tuple(self.activations.shape)}; Grad-CAM "
                f"needs a spatial (N, C, H, W) feature map")

        # Compute channel weights via global average pooling of gradients
        gradients = self.gradients[0].detach().cpu().numpy()
        activations = self.activations[0].detach().cpu().numpy()

        weights = np.mean(gradients, axis=(1, 2))  # (C,)
        cam = np.tensordot(weights, activations, axes=(0, 0)).astype(np.float32)

        cam = np.maximum(cam, 0)  # ReLU
        self.raw_cam_max = float(np.max(cam)) if cam.size else 0.0
        if not np.isfinite(self.raw_cam_max):
            raise GradCAMUnsupported("Grad-CAM produced non-finite values")

        # Normalize to [0.0, 1.0]
        if self.raw_cam_max > 0:
            cam = cam / self.raw_cam_max

        # Resize to input tensor dimension (H, W)
        img_h, img_w = input_tensor.shape[2], input_tensor.shape[3]
        cam_pil = Image.fromarray((cam * 255.0).astype(np.uint8)).resize((img_w, img_h), Image.Resampling.BILINEAR)
        cam_resized = np.array(cam_pil, dtype=np.float32) / 255.0

        return cam_resized

    def raw_cams(self, input_tensor: torch.Tensor, target_class: int = 1,
                 target: str = "logit_margin"):
        """
        Unnormalised Grad-CAM maps for a batch of windows in one forward/backward pass.

        Returns (cams, logits): cams is (N, h, w) float32 at the target layer's resolution,
        after the ReLU but before any normalisation, so values are comparable across the
        windows of one image (same model, layer and target quantity). logits is (N, K).

        Batching is exact only in eval mode, where BatchNorm uses running statistics and
        the windows do not interact: the gradient of the summed per-window targets with
        respect to window i's activations is then the gradient of window i's own target.
        """
        if target not in GRADCAM_TARGETS:
            raise ValueError(f"target must be one of {GRADCAM_TARGETS}, got {target!r}")
        self.model.eval()
        self.model.zero_grad()
        self.gradients = None
        self.activations = None
        self._register()
        try:
            with torch.enable_grad():
                logits = self.model(input_tensor)
                n = input_tensor.shape[0]
                if logits.ndim != 2 or logits.shape[0] != n or logits.shape[1] <= target_class:
                    raise GradCAMUnsupported(
                        f"expected ({n}, num_classes) logits, got {tuple(logits.shape)}")
                if target == "logit_margin":
                    if logits.shape[1] != 2:
                        raise GradCAMUnsupported("logit_margin needs a two-class head")
                    scores = logits[:, target_class] - logits[:, 1 - target_class]
                else:
                    scores = logits[:, target_class]
                if not scores.requires_grad:
                    raise GradCAMUnsupported("model output does not depend on trainable inputs")
                scores.sum().backward()
        finally:
            self.remove()

        self.last_logits = logits.detach().cpu()
        if self.activations is None or self.gradients is None:
            raise GradCAMUnsupported("target layer did not take part in the forward/backward pass")
        if self.activations.ndim != 4:
            raise GradCAMUnsupported(
                f"target layer output has shape {tuple(self.activations.shape)}; Grad-CAM "
                f"needs a spatial (N, C, H, W) feature map")

        gradients = self.gradients.detach().cpu().numpy()
        activations = self.activations.detach().cpu().numpy()
        weights = gradients.mean(axis=(2, 3))  # (N, C)
        cams = np.maximum(np.einsum("nc,nchw->nhw", weights, activations), 0).astype(np.float32)
        if not np.all(np.isfinite(cams)):
            raise GradCAMUnsupported("Grad-CAM produced non-finite values")
        self.raw_cam_max = float(cams.max()) if cams.size else 0.0
        return cams, self.last_logits


def heatmap_to_rgba(heatmap: np.ndarray, cmap_name: str = "jet") -> np.ndarray:
    """
    Colour a [0, 1] heatmap and make its opacity proportional to the value, so a viewer can
    lay it over the original image: zero attribution is fully transparent.
    """
    heatmap = np.clip(np.nan_to_num(heatmap, nan=0.0), 0.0, 1.0)
    rgba = (plt.get_cmap(cmap_name)(heatmap) * 255.0).astype(np.uint8)
    rgba[..., 3] = (heatmap * 255.0).round().astype(np.uint8)
    return rgba


def png_b64(array: np.ndarray) -> str:
    """Encode a uint8 image array as a base64 PNG string (no data: prefix)."""
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def generate_gradcam_overlay(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    input_tensor: torch.Tensor,
    original_img_np: np.ndarray = None,
    output_path: str = None,
    target: str = "logit",
    alpha: float = 0.5,
    details: dict = None,
) -> tuple:
    """
    Generate RGB Grad-CAM heatmap overlay and base64 PNG string representation.

    Args:
        model: PyTorch CNN model.
        target_layer: CNN layer to extract activations/gradients from.
        input_tensor: Image tensor (1, C, H, W) — C is 3 for the RGB spatial branch,
            1 for luma-domain models such as JPEGNet.
        original_img_np: uint8 array to overlay onto, either (H, W) or (H, W, 3).
        output_path: File path to save output PNG overlay.
        target: 'logit' (default, original behaviour) or 'logit_margin'; see
            GradCAM.generate_heatmap.
        alpha: heatmap weight in the blend, in [0, 1]. 0.5 is the original 50/50 blend.
        details: optional dict filled in place with the raw heatmap (H, W) in [0, 1], the
            logits of the explained forward pass, `raw_cam_max` and `status`
            ('generated', or 'empty' when no location raised the target score).

    Raises GradCAMUnsupported when the model/layer cannot be attributed.

    Returns:
        tuple: (overlay_rgb_uint8, base64_png_str)
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    gradcam = GradCAM(model, target_layer)
    heatmap = gradcam.generate_heatmap(input_tensor, target_class=1, target=target)

    if original_img_np is None:
        # Reconstruct from the tensor. squeeze() drops the batch dim and, for a 1-channel
        # input, the channel dim too — so a 3-channel tensor arrives as (C, H, W) and has to
        # be moved to channel-last before it can be treated as an image.
        img_np = (input_tensor.squeeze(0).cpu().numpy() * 255.0).astype(np.uint8)
        img_np = img_np[0] if img_np.shape[0] == 1 else np.transpose(img_np, (1, 2, 0))
    else:
        img_np = original_img_np

    # Convert original image to 3-channel RGB
    if img_np.ndim == 2:
        img_rgb = np.stack([img_np] * 3, axis=-1)
    else:
        img_rgb = img_np

    h, w = img_rgb.shape[:2]

    # The heatmap comes back at the *tensor's* resolution. When the overlay target is a
    # different size the blend below would broadcast-fail, so match it to the image first.
    # Interpolating the heatmap is safe — unlike the input image, it carries no LSB plane.
    if heatmap.shape != (h, w):
        heatmap = np.array(
            Image.fromarray((heatmap * 255.0).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0

    cmap = plt.get_cmap('jet')
    heatmap_colored = (cmap(heatmap)[:, :, :3] * 255.0).astype(np.uint8)

    # Blend original image and heatmap (50/50 by default)
    overlay = ((1.0 - alpha) * img_rgb + alpha * heatmap_colored).clip(0, 255).astype(np.uint8)

    if details is not None:
        details.update(
            heatmap=heatmap,
            logits=gradcam.last_logits,
            raw_cam_max=gradcam.raw_cam_max,
            status="generated" if gradcam.raw_cam_max > 0 else "empty",
            target=target,
            alpha=alpha,
        )

    # Save to PNG file if output_path specified
    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        Image.fromarray(overlay).save(output_path)

    # Encode to base64 data string
    return overlay, png_b64(overlay)
