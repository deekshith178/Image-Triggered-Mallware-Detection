"""
Robustness evaluation on separate copies of held-out test images.

Flow:
 1. Sample whole cover groups (the clean cover plus every stego file made from it) from the
    held-out test manifest, deterministically by seed.
 2. Refuse to run if any sampled cover_id also appears in a train/val manifest, or if the
    output directory lies inside the dataset (junctions resolved).
 3. Hash every source file, byte-copy it into <output>/copies/original/, verify the copy.
    All transforms read the copy, never the dataset.
 4. For every transform and image: write the transformed copy, decode it, measure pixel/LSB
    change and (stego only) payload integrity, then score it with each detector.
 5. Re-hash the sources to prove they were not modified.
 6. Aggregate per transform x detector: AUC with nominal labels and with payload-verified
    labels, frozen-threshold TPR/FPR/P_E, score shifts, prediction flips, paired bootstrap
    CIs for delta-AUC, and a payload-status table. Spatial (PNG) and JPEG transforms are
    aggregated and reported separately.

Transformed copies inherit the test split; they are listed in transformed_manifest.csv with
split=test and source cover_id so they can never be mixed into training data.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from app.robustness.payload import (INVALID_POSITIVE, VALID_POSITIVE, assess_payload,
                                    load_rgb, lsb_plane_change, payload_extent)
from app.robustness.transforms import (JPEG, SPATIAL, TRANSFORMS, TransformNotApplicable,
                                       apply_transform, select_transforms, sha256_file)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_THRESHOLD_FILES = [
    "reports/evaluation_full/classical_test/frozen_thresholds.json",
    # Later files override earlier ones per detector: the chi-square threshold was
    # re-selected after the infeasible-target fix (2026-10-15).
    "reports/evaluation_full/chi_square_test_fixed/frozen_thresholds.json",
]
DEFAULT_HOLDOUT_CHECK = ["data/processed/manifest_train.csv", "data/processed/manifest_val.csv"]
SPATIAL_DETECTORS = ("chi_square", "rs_analysis", "sample_pair", "srnet")
JPEG_ONLY_DETECTORS = ("dct_histogram",)
CODE_FILES = [
    "app/robustness/transforms.py", "app/robustness/payload.py", "app/robustness/pipeline.py",
    "app/robustness/report.py", "app/evaluation/detectors.py", "app/classical/chi_square.py",
    "app/classical/rs_analysis.py", "app/classical/sample_pair.py",
    "app/jpeg_dl/dct_histogram.py", "app/spatial_dl/predict.py", "app/spatial_dl/dataset.py",
]


class RobustnessGuardError(RuntimeError):
    """A safety precondition failed (split leakage, output inside the dataset, ...)."""


# --- guards -------------------------------------------------------------------------------

def _resolve(p, root: Path = PROJECT_ROOT) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (root / p)


def protected_roots(rel_paths, project_root: Path = PROJECT_ROOT) -> List[Path]:
    """Real (junction-resolved) top-level directories that hold the source images."""
    roots = {Path(os.path.realpath(project_root / "dataset"))}
    for rp in rel_paths:
        first = Path(rp).parts[0] if not Path(rp).is_absolute() else None
        if first:
            roots.add(Path(os.path.realpath(project_root / first)))
        else:
            roots.add(Path(os.path.realpath(Path(rp).parent)))
    return sorted(roots)


def assert_output_outside(output_dir: Path, roots: List[Path]) -> None:
    out = Path(os.path.realpath(output_dir))
    for r in roots:
        if out == r or r in out.parents:
            raise RobustnessGuardError(
                f"Output directory {out} is inside the source dataset root {r}; refusing to "
                f"write transformed copies next to the originals.")


def check_split_isolation(selected_cover_ids, manifest_path: Path, other_manifests,
                          project_root: Path = PROJECT_ROOT) -> Dict:
    """Fail if the evaluated covers also occur in any train/val manifest."""
    report = {"checked_manifests": [], "overlap": {}}
    src = os.path.realpath(manifest_path)
    selected = {str(c) for c in selected_cover_ids}
    for m in other_manifests:
        mp = _resolve(m, project_root)
        if os.path.realpath(mp) == src:
            raise RobustnessGuardError(f"Evaluation manifest {mp} is also listed as a holdout-check "
                                       f"(train/val) manifest.")
        if not mp.is_file():
            report["checked_manifests"].append({"path": str(m), "status": "missing"})
            continue
        ids = set(pd.read_csv(mp, usecols=["cover_id"])["cover_id"].astype(str))
        overlap = sorted(selected & ids)
        report["checked_manifests"].append({"path": str(m), "status": "checked",
                                            "cover_ids": len(ids), "overlap": len(overlap)})
        if overlap:
            report["overlap"][str(m)] = overlap[:20]
    if report["overlap"]:
        raise RobustnessGuardError(f"Cover leakage between the evaluation sample and "
                                   f"{list(report['overlap'])}: {report['overlap']}")
    return report


def select_cover_groups(df: pd.DataFrame, n_covers: Optional[int], seed: int) -> pd.DataFrame:
    """Whole cover groups (exactly one clean + its stego files), deterministic by seed."""
    df = df.copy()
    df["cover_id"] = df["cover_id"].astype(str)
    clean_counts = df[df["label"] == 0].groupby("cover_id").size()
    stego_counts = df[df["label"] == 1].groupby("cover_id").size()
    eligible = sorted(set(clean_counts[clean_counts == 1].index) & set(stego_counts.index))
    rng = np.random.default_rng(seed)
    if n_covers is not None and n_covers < len(eligible):
        eligible = sorted(rng.choice(eligible, size=n_covers, replace=False).tolist())
    return df[df["cover_id"].isin(eligible)].sort_values(["cover_id", "label", "rel_path"]) \
        .reset_index(drop=True)


# --- detectors ----------------------------------------------------------------------------

class DCTHistogramAdapter:
    """JPEG-only adapter for app/jpeg_dl/dct_histogram.py; refuses non-JPEG files.

    The underlying function recomputes a float block DCT from *decoded* pixels and rounds
    it; it does not read the quantised coefficients stored in the JPEG bitstream. Its
    output here is a false-alarm measurement on payload-free JPEGs, nothing more.
    """
    name = "dct_histogram"

    def __init__(self):
        from app.jpeg_dl.dct_histogram import analyze_dct_histogram
        self._fn = analyze_dct_histogram

    def predict(self, image_path):
        from PIL import Image
        with Image.open(image_path) as img:
            if (img.format or "").upper() != "JPEG":
                raise ValueError("dct_histogram adapter only accepts JPEG files")
            luma = np.array(img.convert("L"), dtype=np.uint8)
        t0 = time.perf_counter()
        res = self._fn(luma)
        p = float(res["p_value"])
        return {"score": round(p, 4), "prediction": int(bool(res["flagged"])),
                "estimated_payload": None,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 3), "raw": res}


_DETECTOR_CACHE: Dict[str, object] = {}


def _get_detector(name: str, srnet_model_path: str):
    if name not in _DETECTOR_CACHE:
        if name == "dct_histogram":
            _DETECTOR_CACHE[name] = DCTHistogramAdapter()
        else:
            from app.evaluation.detectors import get_detector
            kwargs = {"model_path": srnet_model_path} if name == "srnet" else {}
            _DETECTOR_CACHE[name] = get_detector(name, **kwargs)
    return _DETECTOR_CACHE[name]


# --- per-group worker ---------------------------------------------------------------------

def _process_group(job: Dict) -> List[Dict]:
    """Transform + score one cover group. Module-level so it pickles for worker processes."""
    if job.get("torch_threads"):
        try:
            import torch
            torch.set_num_threads(job["torch_threads"])
        except Exception:
            pass
    work_dir = Path(job["work_dir"])
    images = job["images"]  # list of dicts with copy_path, label, ...
    cover = next(i for i in images if i["label"] == 0)
    cover_rgb = load_rgb(cover["copy_path"])
    originals = {i["copy_path"]: load_rgb(i["copy_path"]) for i in images}
    extents = {i["copy_path"]: payload_extent(cover_rgb, originals[i["copy_path"]])
               for i in images if i["label"] == 1}

    rows = []
    for tname in job["transforms"]:
        t = TRANSFORMS[tname]
        out_dir = work_dir / tname / str(cover["cover_id"])
        for img in images:
            row = {k: img[k] for k in ("cover_id", "rel_path", "source_sha256", "label",
                                       "algorithm", "variant")}
            row.update({"transform": t.name, "family": t.family, "domain": t.domain})
            try:
                out_path = apply_transform(t, Path(img["copy_path"]), out_dir)
            except TransformNotApplicable as e:
                row.update({"transform_error": str(e)})
                rows.append(row)
                continue
            from PIL import Image
            with Image.open(out_path) as o:
                row.update({"out_format": o.format, "out_mode": o.mode,
                            "out_width": o.size[0], "out_height": o.size[1]})
            row["out_sha256"] = sha256_file(out_path)
            row["out_bytes"] = out_path.stat().st_size
            out_rgb = load_rgb(out_path)
            orig_rgb = originals[img["copy_path"]]
            row.update(lsb_plane_change(orig_rgb, out_rgb, t.point_map))
            if img["label"] == 1:
                ext = extents[img["copy_path"]]
                row.update(assess_payload(orig_rgb, out_rgb, ext, t.point_map))
                row["payload_last_row"] = ext.get("last_row")
            else:
                row["payload_status"] = "no_payload"

            for d in job["detectors"]:
                if d in JPEG_ONLY_DETECTORS and t.domain != JPEG:
                    continue
                try:
                    res = _get_detector(d, job["srnet_model_path"]).predict(str(out_path))
                    row[f"{d}_score"] = float(res["score"])
                    row[f"{d}_pred_default"] = int(res["prediction"])
                    if res.get("estimated_payload") is not None:
                        row[f"{d}_est_payload"] = float(res["estimated_payload"])
                except Exception as e:  # recorded, never silently dropped
                    row[f"{d}_error"] = f"{type(e).__name__}: {e}"
            rows.append(row)
            if not job["keep_transformed"] and t.op is not None:
                out_path.unlink(missing_ok=True)
    return rows


# --- metrics ------------------------------------------------------------------------------

def _auc(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    """Rank-based ROC-AUC with tie correction; None if a class is missing."""
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = pd.Series(np.concatenate([pos, neg])).rank(method="average").to_numpy()
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _rate(mask_pred, mask_group) -> Optional[float]:
    n = int(mask_group.sum())
    return round(100.0 * float(mask_pred[mask_group].mean()), 2) if n else None


def _paired_delta_auc_ci(base: pd.DataFrame, cur: pd.DataFrame, col: str, n_boot: int,
                         seed: int) -> Optional[List[float]]:
    """95% CI of AUC(cur) - AUC(base), bootstrapping cover groups (pairs kept together)."""
    covers = np.array(sorted(set(base["cover_id"]) & set(cur["cover_id"])))
    if len(covers) < 5 or n_boot <= 0:
        return None

    def index(frame):
        y, s = frame["label"].to_numpy(), frame[col].to_numpy(dtype=float)
        pos = {c: np.flatnonzero(frame["cover_id"].to_numpy() == c) for c in covers}
        return y, s, pos

    yb, sb, ib = index(base)
    yc, sc, ic = index(cur)
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        pick = rng.choice(covers, size=len(covers), replace=True)
        jb = np.concatenate([ib[c] for c in pick])
        jc = np.concatenate([ic[c] for c in pick])
        a0, a1 = _auc(yb[jb], sb[jb]), _auc(yc[jc], sc[jc])
        if a0 is not None and a1 is not None:
            deltas.append(a1 - a0)
    if len(deltas) < n_boot * 0.5:
        return None
    return [round(float(np.percentile(deltas, 2.5)), 4), round(float(np.percentile(deltas, 97.5)), 4)]


def compute_transform_metrics(per_image: pd.DataFrame, detectors: List[str],
                              thresholds: Dict[str, Dict], n_boot: int = 500,
                              seed: int = 42, per_family: bool = True) -> List[Dict]:
    """Rows per transform x detector, pooled (algorithm='all') and per stego family."""
    rows = []
    base_tr = per_image[per_image["transform"] == "original_copy"]
    families = (sorted(per_image.loc[per_image["label"] == 1, "algorithm"].dropna().unique())
                if per_family and "algorithm" in per_image.columns else [])
    for tname, cur_tr in per_image.groupby("transform", sort=False):
        t = TRANSFORMS[tname]
        for fam in ["all"] + families:
            # A family slice keeps every clean cover and only that family's stego files.
            if fam == "all":
                cur_all, base_all = cur_tr, base_tr
            else:
                cur_all = cur_tr[(cur_tr["label"] == 0) | (cur_tr["algorithm"] == fam)]
                base_all = base_tr[(base_tr["label"] == 0) | (base_tr["algorithm"] == fam)]
            rows.extend(_metrics_for(tname, t, fam, cur_all, base_all, detectors, thresholds,
                                     n_boot, seed))
    return rows


def _metrics_for(tname, t, fam, cur_all, base_all, detectors, thresholds, n_boot, seed):
    rows = []
    for det in detectors:
        col = f"{det}_score"
        if col not in cur_all.columns:
            continue
        cur = cur_all[cur_all[col].notna()]
        if cur.empty:
            continue
        thr_info = thresholds.get(det)
        thr = thr_info["threshold"] if thr_info else None
        y = cur["label"].to_numpy()
        s = cur[col].to_numpy(dtype=float)
        status = cur["payload_status"].to_numpy()
        present = (y == 1) & np.isin(status, VALID_POSITIVE)
        invalid = (y == 1) & np.isin(status, INVALID_POSITIVE)
        clean = y == 0
        valid = clean | present
        pred = (s >= thr) if thr is not None else cur[f"{det}_pred_default"].to_numpy() == 1

        entry = {
            "transform": tname, "domain": t.domain, "family": t.family, "detector": det,
            "algorithm": fam,
            "n_images": int(len(cur)), "n_clean": int(clean.sum()),
            "n_stego": int((y == 1).sum()), "n_stego_payload_present": int(present.sum()),
            "n_stego_payload_invalid": int(invalid.sum()),
            "n_stego_payload_corrupted": int(((y == 1) & (status == "altered_corrupted")).sum()),
            "n_stego_payload_destroyed": int(((y == 1) & (status == "destroyed")).sum()),
            "threshold": thr, "threshold_source": thr_info["source"] if thr_info else
            "adapter default rule (no val-frozen threshold available)",
            "auc_nominal": _auc(y, s),
            "auc_payload_verified": _auc(y[valid], s[valid]) if present.any() else None,
            "fpr_clean": _rate(pred, clean),
            "tpr_payload_present": _rate(pred, present),
            "flag_rate_payload_invalid": _rate(pred, invalid),
            "flag_rate_payload_corrupted": _rate(pred, (y == 1) & (status == "altered_corrupted")),
            "flag_rate_payload_destroyed": _rate(pred, (y == 1) & (status == "destroyed")),
            "tpr_nominal": _rate(pred, y == 1),
            "pixels_identical_fraction": round(float(cur["pixels_identical"].astype(float).mean()), 4)
            if "pixels_identical" in cur.columns else None,
            "mean_score_clean": round(float(s[clean].mean()), 4) if clean.any() else None,
            "mean_score_stego": round(float(s[y == 1].mean()), 4) if (y == 1).any() else None,
            "errors": int(cur_all[f"{det}_error"].notna().sum())
            if f"{det}_error" in cur_all.columns else 0,
        }
        fpr, tpr = entry["fpr_clean"], entry["tpr_payload_present"]
        entry["p_e_payload_verified"] = (round(0.5 * fpr / 100 + 0.5 * (1 - tpr / 100), 4)
                                         if fpr is not None and tpr is not None else None)

        # Paired comparison against the untouched copy of the same images.
        base = base_all[base_all[col].notna()]
        merged = cur[["rel_path", col, "label"]].merge(
            base[["rel_path", col]], on="rel_path", suffixes=("", "_orig"))
        if not merged.empty:
            d = merged[col] - merged[f"{col}_orig"]
            lab = merged["label"].to_numpy()
            entry["mean_score_shift_clean"] = round(float(d[lab == 0].mean()), 4) if (lab == 0).any() else None
            entry["mean_score_shift_stego"] = round(float(d[lab == 1].mean()), 4) if (lab == 1).any() else None
            entry["max_abs_score_shift"] = round(float(d.abs().max()), 4)
            entry["scores_identical_to_original"] = bool((d.abs() < 1e-12).all())
            if thr is not None:
                now, before = merged[col] >= thr, merged[f"{col}_orig"] >= thr
                entry["prediction_flip_rate"] = round(100.0 * float((now != before).mean()), 2)
                entry["new_false_positives"] = int(((lab == 0) & now & ~before).sum())
        a0 = _auc(base["label"].to_numpy(), base[col].to_numpy(dtype=float)) if not base.empty else None
        entry["auc_original"] = a0
        is_base = tname == "original_copy"
        if entry["auc_nominal"] is not None and a0 is not None:
            entry["delta_auc_nominal"] = round(entry["auc_nominal"] - a0, 4)
            entry["delta_auc_nominal_ci95"] = ([0.0, 0.0] if is_base else
                                               _paired_delta_auc_ci(base, cur, col, n_boot, seed))
        if entry["auc_payload_verified"] is not None and a0 is not None:
            # Same images on both sides: the transformed copies whose payload survived,
            # their clean covers, and the untouched originals of exactly those files.
            cur_valid = cur[valid]
            base_valid = base[base["rel_path"].isin(cur_valid["rel_path"])]
            a0v = _auc(base_valid["label"].to_numpy(), base_valid[col].to_numpy(dtype=float))
            if a0v is not None:
                entry["auc_original_same_images"] = round(a0v, 4)
                entry["delta_auc_payload_verified"] = round(entry["auc_payload_verified"] - a0v, 4)
                entry["delta_auc_payload_verified_ci95"] = (
                    [0.0, 0.0] if is_base else
                    _paired_delta_auc_ci(base_valid, cur_valid, col, n_boot, seed))
        for k in ("auc_nominal", "auc_payload_verified", "auc_original"):
            if entry.get(k) is not None:
                entry[k] = round(entry[k], 4)
        rows.append(entry)
    return rows


def payload_status_table(per_image: pd.DataFrame) -> List[Dict]:
    out = []
    stego = per_image[per_image["label"] == 1]
    for (tname, algo), g in stego.groupby(["transform", "algorithm"], sort=False):
        counts = g["payload_status"].value_counts().to_dict()
        out.append({"transform": tname, "domain": TRANSFORMS[tname].domain, "algorithm": algo,
                    "n": int(len(g)), **{k: int(v) for k, v in counts.items()},
                    "mean_ber": round(float(g["payload_ber"].dropna().mean()), 4)
                    if "payload_ber" in g and g["payload_ber"].notna().any() else None,
                    "mean_retained_fraction": round(float(g["payload_retained_fraction"].dropna().mean()), 4)
                    if "payload_retained_fraction" in g and g["payload_retained_fraction"].notna().any()
                    else None})
    return out


# --- provenance ---------------------------------------------------------------------------

def load_thresholds(files: List[str], project_root: Path = PROJECT_ROOT) -> Dict[str, Dict]:
    merged: Dict[str, Dict] = {}
    for f in files:
        p = _resolve(f, project_root)
        if not p.is_file():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        digest = sha256_file(p)
        for det, cfg in data.items():
            if isinstance(cfg, dict) and "selected_threshold" in cfg:
                merged[det] = {"threshold": float(cfg["selected_threshold"]), "source": str(f),
                               "source_sha256": digest, "strategy": cfg.get("strategy"),
                               "target_fpr": cfg.get("target_fpr"),
                               "target_met": cfg.get("target_met"),
                               "selected_on": "validation split (manifest_val.csv)"}
    return merged


def checkpoint_info(path: Path) -> Dict:
    info = {"path": str(path), "exists": path.is_file()}
    if not path.is_file():
        return info
    info.update({"sha256": sha256_file(path), "bytes": path.stat().st_size,
                 "mtime_utc": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()})
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        for k in ("arch", "in_channels", "img_size", "crop_mode", "best_epoch", "best_val_acc",
                  "best_val_auc", "selection_metric", "val_majority_baseline", "epoch"):
            if k in ck:
                v = ck[k]
                info[k] = v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
        auc = ck.get("best_val_auc")
        info["validated_ranking"] = bool(auc is not None and auc >= 0.6)
        if not info["validated_ranking"]:
            info["warning"] = ("Checkpoint has no recorded validation ROC-AUC >= 0.6 (run1 was "
                               "selected on val accuracy and collapsed to ~0.505). Its robustness "
                               "numbers do not describe a working detector.")
    except Exception as e:
        info["load_error"] = str(e)
    return info


def environment_info() -> Dict:
    import importlib
    vers = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "PIL", "scipy", "pandas", "sklearn", "torch"):
        try:
            vers[mod] = importlib.import_module(mod).__version__
        except Exception:
            vers[mod] = None
    # SRNet scores differ by up to ~1e-4 between CPU and CUDA kernels; record which was used.
    try:
        import torch
        vers["torch_device"] = (f"cuda: {torch.cuda.get_device_name(0)}"
                                if torch.cuda.is_available() else "cpu")
    except Exception:
        vers["torch_device"] = None
    return vers


# --- driver -------------------------------------------------------------------------------

class RobustnessPipeline:
    def __init__(self, manifest: str = "data/processed/manifest_test.csv",
                 output_dir: str = "reports/robustness/run",
                 n_covers: Optional[int] = 200, seed: int = 42,
                 detectors: Optional[List[str]] = None,
                 transforms: Optional[List[str]] = None,
                 threshold_files: Optional[List[str]] = None,
                 holdout_check_manifests: Optional[List[str]] = None,
                 srnet_model_path: str = "models/spatial_srnet.pt",
                 workers: int = 1, keep_transformed: bool = False, n_bootstrap: int = 500,
                 project_root: Path = PROJECT_ROOT):
        self.project_root = Path(project_root)
        self.manifest = _resolve(manifest, self.project_root)
        self.output_dir = _resolve(output_dir, self.project_root)
        self.n_covers, self.seed = n_covers, seed
        self.detectors = list(detectors or ["chi_square", "rs_analysis", "sample_pair",
                                            "dct_histogram"])
        unknown = [d for d in self.detectors if d not in SPATIAL_DETECTORS + JPEG_ONLY_DETECTORS]
        if unknown:
            raise ValueError(f"Unknown detectors {unknown}")
        self.transforms = select_transforms(transforms)
        self.threshold_files = list(DEFAULT_THRESHOLD_FILES if threshold_files is None
                                    else threshold_files)
        self.holdout = list(DEFAULT_HOLDOUT_CHECK if holdout_check_manifests is None
                            else holdout_check_manifests)
        self.srnet_model_path = str(_resolve(srnet_model_path, self.project_root))
        self.workers, self.keep_transformed = max(1, int(workers)), keep_transformed
        self.n_bootstrap = n_bootstrap

    def run(self) -> Dict:
        t_start = time.time()
        # Hash the checkpoint before scoring; it is re-hashed afterwards so a model swapped
        # mid-run (e.g. run2 copied into models/) cannot be misattributed in the report.
        ckpt_before = (checkpoint_info(Path(self.srnet_model_path))
                       if "srnet" in self.detectors else None)
        df = pd.read_csv(self.manifest)
        sample = select_cover_groups(df, self.n_covers, self.seed)
        if sample.empty:
            raise RobustnessGuardError("No complete cover groups (1 clean + stego) in the manifest.")
        isolation = check_split_isolation(sample["cover_id"].unique(), self.manifest,
                                          self.holdout, self.project_root)
        roots = protected_roots(sample["rel_path"], self.project_root)
        assert_output_outside(self.output_dir, roots)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Hash, copy, verify.
        copy_root = self.output_dir / "copies" / "original"
        images, pre_hashes = [], {}
        for r in sample.itertuples(index=False):
            src = _resolve(r.rel_path, self.project_root)
            digest = sha256_file(src)
            pre_hashes[str(src)] = (digest, src.stat().st_mtime_ns)
            dst = copy_root / str(r.cover_id) / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            if sha256_file(dst) != digest:
                raise RobustnessGuardError(f"Copy of {src} does not match its source hash.")
            images.append({"cover_id": str(r.cover_id), "rel_path": r.rel_path,
                           "source_sha256": digest, "label": int(r.label),
                           "algorithm": r.algorithm, "variant": r.variant,
                           "copy_path": str(dst)})

        groups: Dict[str, List[Dict]] = {}
        for im in images:
            groups.setdefault(im["cover_id"], []).append(im)
        torch_threads = max(1, (os.cpu_count() or 2) // self.workers) if "srnet" in self.detectors else None
        jobs = [{"images": g, "transforms": [t.name for t in self.transforms],
                 "detectors": self.detectors, "work_dir": str(self.output_dir / "copies"),
                 "srnet_model_path": self.srnet_model_path,
                 "keep_transformed": self.keep_transformed, "torch_threads": torch_threads}
                for _, g in sorted(groups.items())]

        rows: List[Dict] = []
        if self.workers == 1:
            for i, job in enumerate(jobs, 1):
                rows.extend(_process_group(job))
                if i % 10 == 0 or i == len(jobs):
                    print(f"  processed {i}/{len(jobs)} cover groups", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=self.workers) as ex:
                for i, res in enumerate(ex.map(_process_group, jobs, chunksize=1), 1):
                    rows.extend(res)
                    if i % 10 == 0 or i == len(jobs):
                        print(f"  processed {i}/{len(jobs)} cover groups", flush=True)

        # Originals must be byte-identical and untouched after the run.
        changed = [p for p, (h, m) in pre_hashes.items()
                   if sha256_file(p) != h or Path(p).stat().st_mtime_ns != m]
        if changed:
            raise RobustnessGuardError(f"Source images changed during the run: {changed[:5]}")

        if ckpt_before is not None:
            ckpt_after = checkpoint_info(Path(self.srnet_model_path))
            if ckpt_after.get("sha256") != ckpt_before.get("sha256"):
                raise RobustnessGuardError(
                    f"SRNet checkpoint changed during the run ({ckpt_before.get('sha256')} -> "
                    f"{ckpt_after.get('sha256')}); scores cannot be attributed to one model.")

        per_image = pd.DataFrame(rows)
        thresholds = load_thresholds(self.threshold_files, self.project_root)
        metrics = compute_transform_metrics(per_image, self.detectors, thresholds,
                                            self.n_bootstrap, self.seed)
        status_table = payload_status_table(per_image)

        results = {
            "schema": "stegoshield.robustness/1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "command": " ".join(sys.argv),
            "runtime_seconds": round(time.time() - t_start, 1),
            "config": {"manifest": self.manifest.relative_to(self.project_root).as_posix()
                       if self.project_root in self.manifest.parents else str(self.manifest),
                       "manifest_sha256": sha256_file(self.manifest),
                       "n_covers_requested": self.n_covers, "seed": self.seed,
                       "detectors": self.detectors, "workers": self.workers,
                       "keep_transformed": self.keep_transformed,
                       "n_bootstrap": self.n_bootstrap},
            "dataset": {"split": "test", "n_cover_groups": len(groups), "n_images": len(images),
                        "labels": {"clean": int((sample["label"] == 0).sum()),
                                   "stego": int((sample["label"] == 1).sum())},
                        "algorithms": sample[sample["label"] == 1]["algorithm"].value_counts().to_dict(),
                        "cover_ids": sorted(groups)},
            "safety": {"split_isolation": isolation,
                       "protected_roots": [str(r) for r in roots],
                       "originals_unchanged": True, "originals_checked": len(pre_hashes),
                       "copies_verified": len(images),
                       "transforms_read_from": "copies/original (never the dataset)"},
            "transforms": [t.describe() for t in self.transforms],
            "thresholds": thresholds,
            "models": {"srnet": ckpt_before if ckpt_before is not None else {"used": False},
                       "jpeg_dl": {"path": "models/jpeg_dl.pt",
                                   "exists": (self.project_root / "models/jpeg_dl.pt").is_file(),
                                   "used": False,
                                   "note": "JPEGNet is not evaluated: no checkpoint and no "
                                           "JPEG-domain stego data."},
                       "classical": {"note": "deterministic code; see code_sha256"}},
            "code_sha256": {f: sha256_file(PROJECT_ROOT / f) for f in CODE_FILES
                            if (PROJECT_ROOT / f).is_file()},
            "environment": environment_info(),
            "metrics": metrics,
            "payload_status": status_table,
        }
        self._write(per_image, results)
        return results

    @staticmethod
    def rebuild_report(output_dir, n_bootstrap: Optional[int] = None,
                       threshold_files: Optional[List[str]] = None,
                       project_root: Path = PROJECT_ROOT) -> Dict:
        """Recompute metrics and reports from a finished run's per_image.csv (no re-scoring)."""
        out = _resolve(output_dir, project_root)
        results = json.loads((out / "robustness_results.json").read_text(encoding="utf-8"))
        per_image = pd.read_csv(out / "per_image.csv", dtype={"cover_id": str})
        if n_bootstrap is not None:
            results["config"]["n_bootstrap"] = n_bootstrap
        if threshold_files is not None:
            results["thresholds"] = load_thresholds(threshold_files, project_root)
        results["metrics"] = compute_transform_metrics(
            per_image, results["config"]["detectors"], results["thresholds"],
            results["config"]["n_bootstrap"], results["config"]["seed"])
        results["payload_status"] = payload_status_table(per_image)
        results["report_rebuilt_utc"] = datetime.now(timezone.utc).isoformat()
        results["code_sha256"] = {f: sha256_file(PROJECT_ROOT / f) for f in CODE_FILES
                                  if (PROJECT_ROOT / f).is_file()}
        pipe = RobustnessPipeline.__new__(RobustnessPipeline)
        pipe.output_dir = out
        pipe._write(per_image, results)
        return results

    def _write(self, per_image: pd.DataFrame, results: Dict) -> None:
        from app.robustness.report import write_dashboard, write_markdown
        out = self.output_dir
        per_image.to_csv(out / "per_image.csv", index=False)
        tm = per_image[["transform", "domain", "cover_id", "rel_path", "label", "algorithm",
                        "payload_status", "out_sha256"]].copy()
        tm.insert(0, "split", "test")
        tm.to_csv(out / "transformed_manifest.csv", index=False, quoting=csv.QUOTE_MINIMAL)
        (out / "robustness_results.json").write_text(json.dumps(results, indent=2, default=str),
                                                     encoding="utf-8")
        write_markdown(results, out / "robustness_report.md")
        write_dashboard(results, out / "robustness_dashboard.html")
