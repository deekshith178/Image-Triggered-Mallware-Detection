"""
Restricted checkpoint loading for the serving path.

`torch.load(..., weights_only=False)` unpickles arbitrary objects, so a tampered or
untrusted .pt file can run code when the API starts scoring. Checkpoints are loaded with
`weights_only=True` instead, allowing only the extra globals our own training scripts
write (the `torch.__version__` object recorded in `runtime`).

A checkpoint that needs anything else is refused with CheckpointLoadError. Operators who
trust such a file can set STEGOSHIELD_ALLOW_UNSAFE_CHECKPOINTS=1 to fall back to a full
unpickle; that fallback is logged as a warning every time it is used.
"""

from __future__ import annotations

import logging
import pickle

import torch

from app.config import env_bool

ALLOW_UNSAFE_ENV = "STEGOSHIELD_ALLOW_UNSAFE_CHECKPOINTS"
logger = logging.getLogger("stegoshield.checkpoints")


class CheckpointLoadError(RuntimeError):
    """The checkpoint could not be loaded safely (or at all)."""


def _safe_globals() -> list:
    allowed = []
    try:
        from torch.torch_version import TorchVersion
        allowed.append(TorchVersion)
    except ImportError:  # pragma: no cover - very old torch
        pass
    return allowed


def load_checkpoint(path: str, map_location="cpu"):
    """Load a checkpoint without executing arbitrary pickled code."""
    try:
        with torch.serialization.safe_globals(_safe_globals()):
            return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, AttributeError, ValueError, EOFError) as exc:
        if env_bool(ALLOW_UNSAFE_ENV, False):
            logger.warning("Loading %s with a full unpickle because %s=1 (restricted load "
                           "failed: %s)", path, ALLOW_UNSAFE_ENV, type(exc).__name__)
            return torch.load(path, map_location=map_location, weights_only=False)
        raise CheckpointLoadError(
            "Checkpoint could not be loaded with restricted unpickling "
            f"({type(exc).__name__}). It is corrupt, truncated, or contains objects other "
            f"than tensors and plain metadata. If you trust the file, set "
            f"{ALLOW_UNSAFE_ENV}=1.") from exc
