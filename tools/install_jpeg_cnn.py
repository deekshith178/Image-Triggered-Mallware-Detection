"""
Verify and install the JPEG CNN detector exported by StegoShield_Colab_JPEG_CNN_alaska2.ipynb.

  .venv/Scripts/python tools/install_jpeg_cnn.py path/to/jpeg_cnn.pt            # check + install
  .venv/Scripts/python tools/install_jpeg_cnn.py path/to/jpeg_cnn.pt --dry_run  # check only

Checks, in order (any failure stops the install and changes nothing):
  1. the file loads with the service's restricted loader and builds the network;
  2. its per-quality lines are complete and ordered (no-stego line <= STEGO line);
  3. the reference JPEGs stored in the file are re-scored on this PC and must match the scores
     Colab recorded (|difference| <= --tolerance, default 0.01). A different JPEG decoder or
     library would change what the network sees; this catches it before any verdict is given.

Install: copies the file to models/jpeg_cnn.pt and adds (or replaces) the CNN rule in
models/decision_policy.json, tied to the file's SHA-256 (any other file is not trusted by the
rule). Qualities whose notebook gate passed may report STEGO DETECTED; the others say only NO
STEGO DETECTED or UNCERTAIN. --no_stego keeps every quality CLEAN-or-UNCERTAIN.
The previous policy file is kept as models/decision_policy.before_jpeg_cnn.json.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ensemble import decision_policy as dp  # noqa: E402
from app.jpeg_dl import cnn_detector as cnn  # noqa: E402

RULE_NAME = "JPEG CNN (ALASKA2 colour)"


def verify(path: Path, tolerance: float) -> dict:
    from app.checkpoints import load_checkpoint
    from PIL import Image
    ckpt = load_checkpoint(str(path))
    model = cnn.CnnModel(ckpt, sha256=cnn._sha256(path))
    by = model.by_quality
    if not by:
        raise SystemExit("the checkpoint has no per-quality lines (meta.by_quality)")
    for q, v in by.items():
        for k in ("stego_line", "clean_line", "threshold"):
            if not isinstance(v.get(k), (int, float)) or not 0 <= v[k] <= 1.0001:
                raise SystemExit(f"QF{q}: {k} missing or out of range ({v.get(k)!r})")
        if v["clean_line"] > v["stego_line"]:
            raise SystemExit(f"QF{q}: the no-stego line {v['clean_line']} is above the STEGO line {v['stego_line']}")
    if not model.reference:
        raise SystemExit("the checkpoint has no reference images to verify the decoder with")
    diffs = []
    for ref in model.reference:
        data = bytes(ref["data"].numpy())
        rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
        got, _ = model.score_rgb(rgb)
        diffs.append(abs(round(got, 4) - float(ref["score"])))
    worst = max(diffs)
    if worst > tolerance:
        raise SystemExit(f"reference scores differ by up to {worst:.4f} (> {tolerance}): this PC decodes or "
                         "computes differently from Colab, so the fitted lines do not apply here")
    return {"model": model, "sha256": model.sha256, "reference_images": len(diffs),
            "max_reference_difference": round(worst, 5)}


def make_rule(model, sha256: str, no_stego: bool) -> dict:
    by = model.by_quality
    qualities = sorted(int(q) for q in by)
    flag = [] if no_stego else [q for q in qualities if by[str(q)].get("may_flag")]
    summary = model.meta.get("test_summary") or {}
    blocked = [q for q in qualities if q not in flag]
    why = None
    if blocked:
        why = ("its pre-set check was not passed for this JPEG quality: on the test data or on clean photos "
               "from other sources more than 1% of clean images (or a 95% upper bound above 2%) crossed that line"
               if not no_stego else "STEGO verdicts from the JPEG CNN were switched off at install time")
    return {
        "name": RULE_NAME, "detector": "cnn", "model_sha256": sha256,
        "scope": {"mode": "RGB", "quality": qualities, "width": 512, "height": 512, "sampling": "1x1/1x1/1x1"},
        "by_quality": {str(q): {"stego": float(by[str(q)]["stego_line"]), "clean": float(by[str(q)]["clean_line"])}
                       for q in qualities},
        "decides_stego": bool(flag), "stego_qualities": flag,
        "why_no_stego": why,
        "source": "ALASKA2 validation + independent clean calibration (StegoShield_Colab_JPEG_CNN_alaska2.ipynb)",
        "validation": {"by_quality": {str(q): summary.get(str(q)) for q in qualities},
                       "independent": model.meta.get("independent"), "best_epoch": model.meta.get("best_epoch"),
                       "trained_utc": model.meta.get("trained_utc"), "decoder": model.meta.get("decoder")},
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--models_dir", default=str(ROOT / "models"))
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--no_stego", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)
    src = Path(a.checkpoint)
    facts = verify(src, a.tolerance)
    rule = make_rule(facts["model"], facts["sha256"], a.no_stego)
    print(f"verified: {src.name} sha256 {facts['sha256'][:16]}…, {facts['reference_images']} reference images, "
          f"max difference {facts['max_reference_difference']}")
    for q, lines in rule["by_quality"].items():
        print(f"  QF{q}: no stego below {lines['clean']:.4f}, STEGO line {lines['stego']:.4f} -> "
              f"{'may report STEGO' if int(q) in rule['stego_qualities'] else 'NO STEGO / UNCERTAIN only'}")
    if a.dry_run:
        print("dry run: nothing installed")
        return 0
    models = Path(a.models_dir)
    policy_path = models / "decision_policy.json"
    policy, problem = dp.load_policy(str(policy_path))
    if problem:
        raise SystemExit(problem)
    dest = models / "jpeg_cnn.pt"
    if src.resolve() != dest.resolve():
        shutil.copyfile(src, dest)
    if cnn._sha256(dest) != facts["sha256"]:
        raise SystemExit("copied file does not match the verified file")
    if policy_path.is_file():
        shutil.copyfile(policy_path, models / "decision_policy.before_jpeg_cnn.json")
    rules = [r for r in policy.jpeg_rules if r.get("name") != RULE_NAME] + [rule]
    flag_text = ("may report STEGO for quality " + "/".join(map(str, rule["stego_qualities"]))
                 if rule["stego_qualities"] else "CLEAN or UNCERTAIN only")
    base = policy.name.split(" + JPEG CNN")[0].replace("abstain-v4", "abstain-v5", 1)
    new = dp.with_overrides(policy, jpeg_rules=rules, name=f"{base} + JPEG CNN on colour 512 px 4:4:4 JPEGs ({flag_text})")
    dp.save_policy(new, str(policy_path))
    dp.load_policy(str(policy_path))                         # must load back
    print(f"installed {dest} and updated {policy_path} ({new.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
