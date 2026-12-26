"""
Spatial Deep Learning Steganalysis Package (SRNet / ZhuNet)
"""

from app.spatial_dl.model import SRNet, ZhuNet
from app.spatial_dl.predict import predict_spatial_dl, load_spatial_model

__all__ = [
    "SRNet",
    "ZhuNet",
    "predict_spatial_dl",
    "load_spatial_model",
    "train_spatial_model",
    "evaluate_spatial_model"
]


def __getattr__(name: str):
    # Training and evaluation are optional entry points in an inference-only image.
    if name == "train_spatial_model":
        from app.spatial_dl.train import train_spatial_model

        return train_spatial_model
    if name == "evaluate_spatial_model":
        from app.spatial_dl.eval import evaluate_spatial_model

        return evaluate_spatial_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
