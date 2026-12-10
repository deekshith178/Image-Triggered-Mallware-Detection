"""
StegoShield Evaluation Pipeline Entry Point

Usage examples:
    # Evaluate all detectors on test split (fast subsampled run for quick feedback):
    python evaluate.py --manifest data/processed/manifest_test.csv --detectors all --max_per_class 50

    # Evaluate SRNet and Ensemble only:
    python evaluate.py --detectors srnet,ensemble --max_per_class 100

    # Evaluate classical statistical detectors only:
    python evaluate.py --detectors chi_square,rs_analysis,sample_pair --max_per_class 50
"""

import sys
from app.evaluation.cli import main

if __name__ == "__main__":
    sys.exit(main())
