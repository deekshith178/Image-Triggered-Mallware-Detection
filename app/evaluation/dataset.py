"""
StegoShield Dataset Interface and Verification for Reproducible Evaluation

Provides a unified, deterministic interface to load dataset manifests, validate sample files,
extract metadata (format, variant, payload rate, algorithm, cover_id), and support reproducible
stratified evaluations without data leakage.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Iterator, Union
import pandas as pd
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class DatasetManifestError(Exception):
    """Raised when a manifest file is missing or invalid."""
    pass


class DatasetImageError(Exception):
    """Raised when dataset image files are missing or unreadable."""
    pass


def resolve_image_path(path: str, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a relative or absolute image path against the project root."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def bin_payload_rate(bpp: Optional[float]) -> str:
    """
    Categorize continuous payload rates into discrete evaluation bins.
    """
    if bpp is None or not np.isfinite(bpp):
        return "unknown"
    if bpp == 0.0:
        return "0.0 bpp (clean)"
    if bpp < 0.01:
        return "< 0.01 bpp (micro-payload)"
    if bpp < 0.05:
        return "0.01 - 0.05 bpp (low)"
    if bpp < 0.12:
        return "0.05 - 0.12 bpp (medium)"
    return ">= 0.12 bpp (high)"


class StegoEvaluationDataset:
    """
    Deterministic dataset abstraction for steganalysis evaluation.
    """

    def __init__(
        self,
        manifest_path: Union[str, Path],
        max_samples: Optional[int] = None,
        max_per_class: Optional[int] = None,
        seed: int = 42,
        validate_images: bool = True,
        project_root: Path = PROJECT_ROOT,
    ):
        self.project_root = Path(project_root)
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_absolute():
            self.manifest_path = (self.project_root / self.manifest_path).resolve()

        if not self.manifest_path.is_file():
            raise DatasetManifestError(
                f"Manifest file not found: {self.manifest_path}. "
                f"Please ensure manifests exist in data/processed/ or run data/build_manifests.py."
            )

        self.seed = seed
        self.max_samples = max_samples
        self.max_per_class = max_per_class

        df = pd.read_csv(self.manifest_path)
        if "label" not in df.columns:
            raise DatasetManifestError(f"Manifest '{self.manifest_path}' missing required 'label' column.")

        path_col = "rel_path" if "rel_path" in df.columns else ("abs_path" if "abs_path" in df.columns else None)
        if path_col is None:
            raise DatasetManifestError(f"Manifest '{self.manifest_path}' missing 'rel_path' or 'abs_path' column.")

        # Ensure types and paths
        df["_resolved_path"] = df[path_col].apply(lambda p: str(resolve_image_path(p, self.project_root)))
        df["label"] = df["label"].astype(int)

        if validate_images:
            existing_mask = df["_resolved_path"].apply(os.path.isfile)
            missing_count = int((~existing_mask).sum())
            if missing_count > 0:
                first_missing = df.loc[~existing_mask, "_resolved_path"].iloc[0]
                if missing_count == len(df):
                    raise DatasetImageError(
                        f"All {len(df)} images in manifest '{self.manifest_path}' are missing on disk. "
                        f"First missing image: {first_missing}"
                    )
                # Keep available images and record filtered count
                df = df[existing_mask].copy()

        self.total_available = len(df)
        if self.total_available == 0:
            raise DatasetImageError(f"No valid image files available for manifest '{self.manifest_path}'.")

        # Standardize metadata columns if absent
        if "algorithm" not in df.columns:
            df["algorithm"] = df["label"].apply(lambda l: "stego_generic" if l == 1 else "clean")
        if "variant" not in df.columns:
            df["variant"] = df["label"].apply(lambda l: "plain" if l == 1 else "clean")
        if "cover_id" not in df.columns:
            df["cover_id"] = df["_resolved_path"].apply(lambda p: Path(p).stem)

        # Parse payload rate
        if "payload_bpp" in df.columns:
            df["payload_bpp"] = pd.to_numeric(df["payload_bpp"], errors="coerce")
        else:
            df["payload_bpp"] = np.nan

        # Fill clean images with 0.0 bpp
        df.loc[df["label"] == 0, "payload_bpp"] = 0.0

        # Deterministic sampling
        if max_per_class is not None and max_per_class > 0:
            group_cols = ["label", "algorithm"] if "algorithm" in df.columns else ["label"]
            sampled_groups = [
                group.sample(min(len(group), max_per_class), random_state=self.seed)
                for _, group in df.groupby(group_cols, as_index=False)
            ]
            df = pd.concat(sampled_groups, ignore_index=True) if sampled_groups else df

        if max_samples is not None and max_samples > 0 and len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=self.seed).reset_index(drop=True)

        self.df = df
        self.records: List[Dict[str, Any]] = df.to_dict("records")
        self.subsampled = len(self.records) < self.total_available

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        return {
            "image_path": rec["_resolved_path"],
            "rel_path": rec.get("rel_path", ""),
            "label": int(rec["label"]),
            "algorithm": str(rec.get("algorithm", "clean" if rec["label"] == 0 else "unknown")),
            "variant": str(rec.get("variant", "clean" if rec["label"] == 0 else "plain")),
            "cover_id": str(rec.get("cover_id", "")),
            "payload_bpp": float(rec["payload_bpp"]) if pd.notna(rec.get("payload_bpp")) else None,
            "format": Path(rec["_resolved_path"]).suffix.lstrip(".").upper() or "UNKNOWN",
            "image_size": str(rec.get("image_size", "512x512")),
            "image_source": str(rec.get("source", "archive(1)")),
            "payload_bin": bin_payload_rate(rec.get("payload_bpp") if pd.notna(rec.get("payload_bpp")) else None)
        }

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for i in range(len(self)):
            yield self[i]

    def get_summary(self) -> Dict[str, Any]:
        """Return dataset partition and demographic summary."""
        clean_count = int((self.df["label"] == 0).sum())
        stego_count = int((self.df["label"] == 1).sum())
        majority_baseline = (max(clean_count, stego_count) / len(self.df) * 100.0) if len(self.df) > 0 else 0.0

        algos = self.df["algorithm"].value_counts().to_dict()
        variants = self.df["variant"].value_counts().to_dict()
        formats = self.df["_resolved_path"].apply(lambda p: Path(p).suffix.lstrip(".").upper()).value_counts().to_dict()

        return {
            "manifest_file": str(self.manifest_path),
            "total_available_in_manifest": self.total_available,
            "evaluated_samples": len(self.df),
            "subsampled": self.subsampled,
            "clean_count": clean_count,
            "stego_count": stego_count,
            "majority_baseline_accuracy": round(majority_baseline, 2),
            "unique_covers": int(self.df["cover_id"].nunique()),
            "algorithms": algos,
            "variants": variants,
            "formats": formats
        }
