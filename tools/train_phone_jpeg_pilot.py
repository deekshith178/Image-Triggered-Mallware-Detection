"""Train a local DCTR pilot on FloreView JPEGs and inert simulated variants."""

import argparse
import csv
import json
import sys
from pathlib import Path

import jpeglib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.jpeg_dl.dctr import dctr_features
from tools.evaluate_independent_clean import wilson
from tools.generate_jpeg_stego import embed, seed_for


def paired_features(path, simulated):
    cover = jpeglib.read_dct(str(path))
    variant = cover.copy()
    variant.Y = embed("nsF5", None, cover.Y, None, 0.4, seed_for(path.stem, "nsF5"))
    if np.array_equal(cover.Y, variant.Y):
        raise ValueError(f"Simulation produced no change: {path}")
    simulated.parent.mkdir(parents=True, exist_ok=True)
    variant.write_dct(str(simulated))
    roundtrip = jpeglib.read_dct(str(simulated))
    for field in ("Y", "Cb", "Cr", "qt", "samp_factor"):
        if not np.array_equal(getattr(variant, field), getattr(roundtrip, field)):
            raise ValueError(f"JPEG round trip changed {field}: {path}")
    clean, facts = dctr_features(path)
    positive, positive_facts = dctr_features(simulated)
    for field in ("width", "height", "mode", "sampling", "quality", "quality_exact"):
        if facts[field] != positive_facts[field]:
            raise ValueError(f"JPEG pair differs in {field}: {path}")
    return [clean, positive], facts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    partitions = ("train", "val", "test")
    for field in ("device", "location", "path"):
        groups = [{row[field] for row in rows if row["split"] == split} for split in partitions]
        if any(not group for group in groups) or sum(map(len, groups)) != len(set.union(*groups)):
            raise ValueError(f"Splits must be nonempty and disjoint by {field}")
    features = {split: [] for split in partitions}
    evidence = []
    for row in rows:
        relative = Path(row["path"])
        pair, facts = paired_features(args.manifest.parent / relative, args.out / "simulated" / relative)
        features[row["split"]].extend(pair)
        evidence.append({**row, **facts})
        print(row["split"], row["path"], facts["sampling"], flush=True)

    def labels(split):
        return np.tile([0, 1], len(features[split]) // 2)

    scaler = StandardScaler().fit(features["train"])
    model = LogisticRegression(C=0.01, max_iter=1000).fit(scaler.transform(features["train"]), labels("train"))
    validation = model.predict_proba(scaler.transform(features["val"]))[:, 1]
    threshold = float(np.nextafter(max(validation[::2]), np.inf))
    scores = model.predict_proba(scaler.transform(features["test"]))[:, 1]
    flags = scores >= threshold
    false_flags, true_flags = int(flags[::2].sum()), int(flags[1::2].sum())
    pairs = len(scores) // 2
    upper = wilson(false_flags, pairs)[1]
    report = {"dataset": "FloreView", "positive_label": "Inert nsF5 simulation, 0.4 bpnzAC",
              "pairs_per_split": {split: len(features[split]) // 2 for split in partitions},
              "validation_threshold": threshold, "test_auc": float(roc_auc_score(labels("test"), scores)),
              "test_false_flags": false_flags, "test_true_flags": true_flags,
              "test_false_flag_wilson_upper": upper,
              "passes_false_alarm_gate": false_flags / pairs <= 0.01 and upper <= 0.02,
              "test_scores": scores.tolist(), "sources": evidence}
    np.savez_compressed(args.out / "pilot_model.npz", mean=scaler.mean_, scale=scaler.scale_,
                        coefficient=model.coef_, intercept=model.intercept_, threshold=threshold)
    (args.out / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key not in ("sources", "test_scores")}, indent=2))


if __name__ == "__main__":
    main()
