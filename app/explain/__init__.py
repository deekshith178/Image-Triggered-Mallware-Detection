"""
Explainability & Visual Interpretability Module (Grad-CAM & Statistical Summaries)
"""

from app.explain.gradcam import (
    GRADCAM_LAYERS,
    HEATMAP_CAVEAT,
    GradCAM,
    GradCAMUnsupported,
    generate_gradcam_overlay,
    heatmap_to_rgba,
    resolve_gradcam_layer,
)

__all__ = [
    "GRADCAM_LAYERS",
    "HEATMAP_CAVEAT",
    "GradCAM",
    "GradCAMUnsupported",
    "generate_gradcam_overlay",
    "heatmap_to_rgba",
    "resolve_gradcam_layer",
]
