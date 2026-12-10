"""
StegoShield Reproducible Steganalysis Evaluation Framework
"""

from app.evaluation.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix,
    compute_roc_auc,
    compute_latency_metrics,
    compute_roc_curve_data,
    compute_precision_recall_curve_data,
    compute_bootstrap_ci,
)
from app.evaluation.dataset import (
    StegoEvaluationDataset,
    DatasetManifestError,
    DatasetImageError,
    bin_payload_rate,
)
from app.evaluation.detectors import (
    BaseDetectorAdapter,
    ChiSquareDetectorAdapter,
    RSAnalysisDetectorAdapter,
    SPADetectorAdapter,
    SequentialChiSquareDetectorAdapter,
    PrefixLSBTextDetectorAdapter,
    SRNetDetectorAdapter,
    EnsembleDetectorAdapter,
    AVAILABLE_DETECTORS,
    get_detector,
    DetectorError,
    DetectorModelError,
    DetectorImageError,
)
from app.evaluation.thresholding import (
    ThresholdOptimizer,
    apply_decision_rule,
    compute_abstention_evaluation,
    save_threshold_config,
    load_threshold_config,
)
from app.evaluation.calibration import (
    ProbabilityCalibrator,
    compute_brier_score,
    compute_ece,
    PROBABILITY_INTERPRETATION_ASSESSMENT,
)
from app.evaluation.integrity import DatasetIntegrityAuditor
from app.evaluation.pipeline import EvaluationPipeline

__all__ = [
    "compute_classification_metrics",
    "compute_confusion_matrix",
    "compute_roc_auc",
    "compute_latency_metrics",
    "compute_roc_curve_data",
    "compute_precision_recall_curve_data",
    "compute_bootstrap_ci",
    "StegoEvaluationDataset",
    "DatasetManifestError",
    "DatasetImageError",
    "bin_payload_rate",
    "BaseDetectorAdapter",
    "ChiSquareDetectorAdapter",
    "RSAnalysisDetectorAdapter",
    "SPADetectorAdapter",
    "SequentialChiSquareDetectorAdapter",
    "PrefixLSBTextDetectorAdapter",
    "SRNetDetectorAdapter",
    "EnsembleDetectorAdapter",
    "AVAILABLE_DETECTORS",
    "get_detector",
    "DetectorError",
    "DetectorModelError",
    "DetectorImageError",
    "ThresholdOptimizer",
    "apply_decision_rule",
    "compute_abstention_evaluation",
    "save_threshold_config",
    "load_threshold_config",
    "ProbabilityCalibrator",
    "compute_brier_score",
    "compute_ece",
    "PROBABILITY_INTERPRETATION_ASSESSMENT",
    "DatasetIntegrityAuditor",
    "EvaluationPipeline",
]
