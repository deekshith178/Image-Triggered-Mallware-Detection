"""
JPEG Domain Steganalysis Package (DCT Block Histogram & JPEGNet)
"""

from app.jpeg_dl.model import JPEGNet
from app.jpeg_dl.dct_histogram import extract_dct_coefficients, analyze_dct_histogram
from app.jpeg_dl.predict import predict_jpeg_dl, load_jpeg_model

__all__ = [
    "JPEGNet",
    "extract_dct_coefficients",
    "analyze_dct_histogram",
    "predict_jpeg_dl",
    "load_jpeg_model",
    "train_jpeg_model",
    "evaluate_jpeg_model"
]


def __getattr__(name: str):
    # Training and evaluation are optional entry points in an inference-only image.
    if name == "train_jpeg_model":
        from app.jpeg_dl.train import train_jpeg_model

        return train_jpeg_model
    if name == "evaluate_jpeg_model":
        from app.jpeg_dl.eval import evaluate_jpeg_model

        return evaluate_jpeg_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
