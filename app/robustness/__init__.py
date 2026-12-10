"""
Robustness evaluation: controlled transformations of held-out test copies, per-copy payload
verification, and PNG/JPEG-separated reporting. See docs/robustness_testing.md.
"""

from app.robustness.payload import assess_payload, lsb_plane_change, payload_extent
from app.robustness.pipeline import (RobustnessGuardError, RobustnessPipeline,
                                     check_split_isolation, compute_transform_metrics,
                                     select_cover_groups)
from app.robustness.transforms import (JPEG, SPATIAL, TRANSFORMS, Transform,
                                       TransformNotApplicable, apply_transform,
                                       select_transforms)

__all__ = [
    "assess_payload", "lsb_plane_change", "payload_extent", "RobustnessGuardError",
    "RobustnessPipeline", "check_split_isolation", "compute_transform_metrics",
    "select_cover_groups", "JPEG", "SPATIAL", "TRANSFORMS", "Transform",
    "TransformNotApplicable", "apply_transform", "select_transforms",
]
