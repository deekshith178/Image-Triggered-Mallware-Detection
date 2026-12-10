"""
Diagnostic for the sequential LSB detectors on covers WITHOUT the dataset's black top border.

Every cover in a manifest is centre-cropped (rows/cols 128..383). The detectors run on
  - the clean crop (null), and
  - the same crop with the real payload of the cover's first stego twin (64-bit big-endian
    length + plaintext, read from the stego LSB stream in B,G,R order, MSB-first)
    re-embedded sequentially from pixel (0, 0) in B,G,R order, truncated to crop capacity.
This is synthetic placement of real payloads in real covers: a diagnostic, NOT a dataset
result. Writes <out_dir>/textured_crops.csv and <out_dir>/summary.md.

Usage: python tools/sequential_lsb_diagnostic.py [--manifest data/processed/manifest_val.csv]
           [--out_dir reports/evaluation_full/sequential_lsb_diagnostic]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.classical.sequential_lsb import (  # noqa: E402
    analyze_prefix_lsb_text,
    analyze_sequential_chi_square,
)

CROP = (slice(128, 384), slice(128, 384))


def reembed(crop: np.ndarray, stego: np.ndarray):
    bits = (stego.reshape(-1, 3) & 1)[:, ::-1].reshape(-1)          # B,G,R order
    length = int.from_bytes(np.packbits(bits[:64]).tobytes(), "big")
    n_bits = min(64 + 8 * length, crop.size)
    flat = crop.reshape(-1, 3)[:, ::-1].reshape(-1).copy()
    flat[:n_bits] = (flat[:n_bits] & 0xFE) | bits[:n_bits]
    return np.ascontiguousarray(flat.reshape(-1, 3)[:, ::-1].reshape(crop.shape)), n_bits


def run(manifest: Path, out_dir: Path):
    m = pd.read_csv(manifest, dtype={"cover_id": str})
    first_stego = m[m["label"] == 1].groupby("cover_id").first()
    rows = []
    for i, r in enumerate(m[m["label"] == 0].itertuples()):
        cover = np.asarray(Image.open(PROJECT_ROOT / r.rel_path).convert("RGB"))
        crop = np.ascontiguousarray(cover[CROP])
        rec = {"cover_id": r.cover_id,
               "black_px_frac": float((crop.reshape(-1, 3).sum(1) == 0).mean()),
               "null_text_E": analyze_prefix_lsb_text(crop)["evidence"],
               "null_pov_score": analyze_sequential_chi_square(crop)["score"]}
        if r.cover_id in first_stego.index:
            s = first_stego.loc[r.cover_id]
            stego = np.asarray(Image.open(PROJECT_ROOT / s.rel_path).convert("RGB"))
            emb, n_bits = reembed(crop, stego)
            rec.update(algorithm=s.algorithm, payload_bits=n_bits,
                       emb_text_E=analyze_prefix_lsb_text(emb)["evidence"],
                       emb_pov_score=analyze_sequential_chi_square(emb)["score"])
        rows.append(rec)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1} covers", flush=True)
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "textured_crops.csv", index=False)

    lines = [
        "# Sequential LSB detectors on textured cover crops (diagnostic)",
        "",
        f"Manifest: `{manifest.as_posix()}`. Clean covers: {len(df)}; crops with <1% black pixels: "
        f"{(df.black_px_frac < 0.01).mean():.1%}.",
        "Synthetic placement of real payloads in real covers; **not a dataset result**.",
        "",
        f"- `prefix_lsb_text` null E: median {df.null_text_E.median():.2f}, "
        f"99th pct {df.null_text_E.quantile(0.99):.2f}, max {df.null_text_E.max():.2f}; "
        f"share with E >= 5: {(df.null_text_E >= 5).mean():.2%}",
        f"- `sequential_chi_square` null score: max {df.null_pov_score.max():.3f}; "
        f"share >= 0.5: {(df.null_pov_score >= 0.5).mean():.2%}",
        "",
        "| Family | n | text AUC | text TPR at E >= 5 | text min E | PoV AUC | PoV TPR at score >= 0.5 |",
        "|---|---|---|---|---|---|---|",
    ]
    emb = df.dropna(subset=["emb_text_E"])
    for fam, g in emb.groupby("algorithm"):
        y = np.r_[np.zeros(len(df)), np.ones(len(g))]
        lines.append(
            f"| {fam} | {len(g)} | {roc_auc_score(y, np.r_[df.null_text_E, g.emb_text_E]):.4f} | "
            f"{(g.emb_text_E >= 5).mean():.1%} | {g.emb_text_E.min():.2f} | "
            f"{roc_auc_score(y, np.r_[df.null_pov_score, g.emb_pov_score]):.4f} | "
            f"{(g.emb_pov_score >= 0.5).mean():.1%} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/processed/manifest_val.csv")
    ap.add_argument("--out_dir", default="reports/evaluation_full/sequential_lsb_diagnostic")
    a = ap.parse_args()
    run(PROJECT_ROOT / a.manifest, PROJECT_ROOT / a.out_dir)
