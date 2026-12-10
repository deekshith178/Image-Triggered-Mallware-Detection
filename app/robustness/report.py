"""
Markdown report and static HTML dashboard for a robustness run.

The weakness summary is rule-based and only states what the measured numbers support:

* A detector with no baseline signal (original-copy AUC < 0.6, or an SRNet checkpoint
  without a validated val AUC) gets no robustness verdict at all: a change in a coin flip
  is not a robustness property.
* "Container dependence": decoded pixels identical for every image, yet scores changed.
* "Detection lost with payload present": payload-verified delta-AUC whose bootstrap 95%
  CI lies entirely below 0 (paired over the same images).
* "False alarms from transformation artifacts": clean FPR up by >= 5 points at the
  val-frozen threshold with at least MIN_NEW_FP newly flagged covers.
* "Flags copies whose payload was destroyed": (informative pairs) >= 50% of at least
  MIN_NEW_FP chance-level (`destroyed`) copies flagged. Flagging `altered_corrupted` copies
  is listed as an observation, not a weakness: residual embedding is still there.
* Payload-destroying transforms: lost detection there is expected and is *not* listed as a
  detector weakness; the transformed stego file is no longer a valid positive.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List

MIN_BASELINE_AUC = 0.6
FPR_JUMP = 5.0
MIN_NEW_FP = 5
STATUS_KEYS = ("preserved", "altered_intact", "altered_corrupted", "destroyed")


def _fmt(v, nd=3):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _ci(v):
    return f"[{v[0]:+.3f}, {v[1]:+.3f}]" if v else "–"


def _fam(m):
    return m.get("algorithm", "all")


def _by(results, domain, family="all"):
    return [m for m in results["metrics"] if m["domain"] == domain and _fam(m) == family]


def _by_any(results, domain):
    return [m for m in results["metrics"] if m["domain"] == domain]


def _families(results):
    return sorted({_fam(m) for m in results["metrics"]} - {"all"})


def _baseline(results) -> Dict[tuple, Dict]:
    """Original-copy rows keyed by (detector, family)."""
    return {(m["detector"], _fam(m)): m for m in results["metrics"]
            if m["transform"] == "original_copy"}


def _informative(results, det, family="all") -> (bool, str):
    base = _baseline(results).get((det, family))
    if base is None or base.get("auc_nominal") is None:
        return False, "no baseline measurement"
    if det == "srnet":
        ck = results.get("models", {}).get("srnet", {})
        if not ck.get("validated_ranking", False):
            return False, ("checkpoint sha256 " + str(ck.get("sha256", "?"))[:12] +
                           " has no validated val AUC (collapsed run1)")
    if base["auc_nominal"] < MIN_BASELINE_AUC:
        return False, f"original-copy AUC {base['auc_nominal']:.3f} < {MIN_BASELINE_AUC}"
    return True, f"original-copy AUC {base['auc_nominal']:.3f}"


def _payload_invalidating(results) -> List[str]:
    """Spatial transforms after which fewer than half the stego copies remain valid positives."""
    agg = {}
    for s in results.get("payload_status", []):
        a = agg.setdefault((s["transform"], s["domain"]), [0, 0])
        a[0] += s.get("preserved", 0) + s.get("altered_intact", 0)
        a[1] += s["n"]
    return [t for (t, dom), (valid, n) in agg.items() if n and valid / n < 0.5]


def classify_weaknesses(results: Dict) -> Dict[str, List[Dict]]:
    """Apply the module-docstring rules per (detector, family); pooled rows use family 'all'."""
    findings = {"weaknesses": [], "expected_losses": [], "verified_invariances": [],
                "not_assessable": [], "baseline_signal": [], "observations": [],
                "payload_invalidating": _payload_invalidating(results)}
    base = _baseline(results)
    for (d, fam), b in sorted(base.items()):
        ok, why = _informative(results, d, fam)
        findings["baseline_signal"].append({"detector": d, "algorithm": fam, "assessable": ok,
                                            "auc_original": b.get("auc_nominal"), "reason": why})
        if not ok and fam == "all":
            findings["not_assessable"].append({"detector": d, "reason": why})

    for m in results["metrics"]:
        if m["domain"] != "spatial" or m["transform"] == "original_copy":
            continue
        t, d, fam = m["transform"], m["detector"], _fam(m)
        b = base.get((d, fam), {})
        ok, _ = _informative(results, d, fam)
        pooled = fam == "all"
        tag = {"detector": d, "transform": t, "algorithm": fam}
        pix = m.get("pixels_identical_fraction")
        frac_present = (m["n_stego_payload_present"] / m["n_stego"]) if m["n_stego"] else 0.0
        if pix == 1.0:
            if not pooled:
                continue  # invariance is a property of the whole image set; report once
            if m.get("scores_identical_to_original"):
                findings["verified_invariances"].append(
                    {**tag, "evidence": "decoded pixels identical for all images and every score unchanged"})
            else:
                findings["weaknesses"].append(
                    {**tag, "kind": "container dependence",
                     "evidence": f"pixels identical but max |score shift| {m.get('max_abs_score_shift')}"})
            continue
        fpr0, fpr1 = b.get("fpr_clean"), m.get("fpr_clean")
        # Clean covers are the same in every family slice, so the FPR rule runs on pooled rows.
        if (pooled and fpr0 is not None and fpr1 is not None and fpr1 - fpr0 >= FPR_JUMP
                and m.get("new_false_positives", 0) >= MIN_NEW_FP):
            findings["weaknesses"].append(
                {**tag, "kind": "false alarms from transformation artifacts",
                 "evidence": f"clean FPR {fpr0:.1f}% -> {fpr1:.1f}% at the val-frozen threshold "
                             f"({m['new_false_positives']} covers newly flagged)"})
        if not ok:
            continue
        fd = m.get("flag_rate_payload_destroyed")
        if fd is not None and fd >= 50.0 and m["n_stego_payload_destroyed"] >= MIN_NEW_FP:
            findings["weaknesses"].append(
                {**tag, "kind": "flags copies whose payload was destroyed",
                 "evidence": f"{fd:.1f}% of {m['n_stego_payload_destroyed']} chance-level copies "
                             f"flagged vs clean FPR {_fmt(fpr1, 1)}%"})
        fc = m.get("flag_rate_payload_corrupted")
        if fc is not None and fc >= 50.0 and m["n_stego_payload_corrupted"] >= MIN_NEW_FP:
            findings["observations"].append(
                {**tag, "evidence": f"still flags {fc:.1f}% of {m['n_stego_payload_corrupted']} "
                                    f"altered-corrupted copies (residual embedding; clean FPR "
                                    f"{_fmt(fpr1, 1)}%)"})
        ci = m.get("delta_auc_payload_verified_ci95")
        if frac_present >= 0.5 and ci and ci[1] < 0:
            findings["weaknesses"].append(
                {**tag, "kind": "detection lost while payload is present",
                 "evidence": f"payload present in {m['n_stego_payload_present']}/{m['n_stego']} stego; "
                             f"AUC {m.get('auc_original_same_images')} -> {m['auc_payload_verified']} "
                             f"(delta 95% CI {_ci(ci)}); TPR {_fmt(b.get('tpr_payload_present'), 1)}% -> "
                             f"{_fmt(m.get('tpr_payload_present'), 1)}%"})
        elif frac_present < 0.5:
            findings["expected_losses"].append(
                {**tag, "evidence": f"payload corrupted/destroyed in {m['n_stego_payload_invalid']}/"
                                    f"{m['n_stego']} stego copies; nominal AUC {m['auc_nominal']} is "
                                    f"not a detection metric"})
    return findings


def _matrix_rows(results, domain, dets):
    rows = []
    trs = []
    for m in _by(results, domain):
        if m["transform"] not in trs:
            trs.append(m["transform"])
    idx = {(m["transform"], m["detector"]): m for m in _by(results, domain)}  # pooled rows
    status = {}
    for s in results["payload_status"]:
        if s["domain"] != domain:
            continue
        agg = status.setdefault(s["transform"], {**{k: 0 for k in STATUS_KEYS}, "n": 0})
        for k in STATUS_KEYS:
            agg[k] += s.get(k, 0)
        agg["n"] += s["n"]
    for t in trs:
        rows.append((t, status.get(t, {}), {d: idx.get((t, d)) for d in dets}))
    return rows


def write_markdown(results: Dict, path: Path) -> None:
    dets = list(results["config"]["detectors"])
    spatial_dets = [d for d in dets if d != "dct_histogram"]
    f = classify_weaknesses(results)
    L = []
    ds, sf = results["dataset"], results["safety"]
    L += ["# StegoShield robustness report", "",
          f"Generated {results['created_utc']} · runtime {results['runtime_seconds']} s · "
          f"schema `{results['schema']}`", "",
          "> **What this measures.** Detector behaviour on transformed *copies* of held-out test "
          "images, with the payload re-verified on every transformed stego copy. PNG/spatial "
          "results and JPEG results are separate sections; neither is evidence for the other. "
          "JPEG-domain steganalysis (JSteg/F5/J-UNIWARD) is **not** evaluated: there is no "
          "JPEG stego data and no JPEG checkpoint.", "",
          "## 1. Provenance", "",
          f"- Manifest: `{results['config']['manifest']}` (sha256 `{results['config']['manifest_sha256'][:16]}…`), "
          f"split **{ds['split']}**",
          f"- Sample: {ds['n_cover_groups']} cover groups, {ds['n_images']} images "
          f"({ds['labels']['clean']} clean / {ds['labels']['stego']} stego), seed {results['config']['seed']}; "
          f"families {ds['algorithms']}",
          f"- Detectors: {', '.join(dets)}; bootstrap resamples: {results['config']['n_bootstrap']}",
          ]
    for d, th in results["thresholds"].items():
        if d in dets:
            L.append(f"- Threshold `{d}` = {th['threshold']} from `{th['source']}` "
                     f"(sha256 `{th['source_sha256'][:12]}…`, {th['strategy']}, target FPR "
                     f"{th['target_fpr']}%, target met: {th['target_met']}, chosen on validation data)")
    for d in dets:
        if d not in results["thresholds"]:
            L.append(f"- Threshold `{d}`: none frozen on validation data; adapter's default rule used")
    sr = results["models"].get("srnet", {})
    if sr.get("exists"):
        L.append(f"- SRNet checkpoint `{sr['path']}` sha256 `{sr['sha256']}` "
                 f"(epoch {sr.get('best_epoch')}, val acc {sr.get('best_val_acc')}, "
                 f"val AUC {sr.get('best_val_auc', 'not recorded')})")
        if sr.get("warning"):
            L.append(f"  - ⚠ {sr['warning']}")
    L.append(f"- JPEGNet: {results['models']['jpeg_dl']['note']}")
    env = results["environment"]
    L.append(f"- Environment: Python {env['python']}, numpy {env['numpy']}, Pillow {env['PIL']}, "
             f"scipy {env['scipy']}, torch {env['torch']}")
    L.append("- Code hashes, transform parameters and per-image source/output sha256: "
             "`robustness_results.json`, `per_image.csv`")
    L += ["", "## 2. Safety checks", "",
          f"- Split isolation: {', '.join(c['path'] + ' (' + c['status'] + ', overlap ' + str(c.get('overlap', '–')) + ')' for c in sf['split_isolation']['checked_manifests'])}",
          f"- Originals unchanged after the run (sha256 + mtime): **{sf['originals_unchanged']}** "
          f"({sf['originals_checked']} files); copies verified: {sf['copies_verified']}",
          f"- Transforms read from `{sf['transforms_read_from']}`; output outside {sf['protected_roots']}",
          "- Transformed copies are listed in `transformed_manifest.csv` with `split=test` and "
          "their source `cover_id`; never add them to a training manifest.", ""]

    L += ["## 3. Robustness weaknesses (measured)", ""]
    if f["not_assessable"]:
        L.append("**Not assessable with all families pooled** (no pooled baseline signal; see the per-family table below):")
        for x in f["not_assessable"]:
            L.append(f"- `{x['detector']}`: {x['reason']}")
        L.append("")
    fams = ["all"] + _families(results)
    sig = {(x["detector"], x["algorithm"]): x for x in f["baseline_signal"]}
    L += ["**Baseline signal** (original-copy AUC; **bold** = assessable, >= "
          f"{MIN_BASELINE_AUC} and, for SRNet, a validated checkpoint). Robustness verdicts are "
          "only issued for assessable detector × family pairs.", "",
          "| Detector | " + " | ".join(fams) + " |", "|" + "---|" * (1 + len(fams))]
    for d in spatial_dets:
        cells = []
        for fam in fams:
            x = sig.get((d, fam))
            if x is None or x["auc_original"] is None:
                cells.append("–")
            else:
                v = f"{x['auc_original']:.3f}"
                cells.append(f"**{v}**" if x["assessable"] else v)
        L.append(f"| `{d}` | " + " | ".join(cells) + " |")
    L.append("")
    if f["weaknesses"]:
        L += ["| Kind | Detector | Family | Transform | Evidence |", "|---|---|---|---|---|"]
        for w in f["weaknesses"]:
            L.append(f"| {w['kind']} | `{w['detector']}` | {w['algorithm']} | `{w['transform']}` | "
                     f"{w['evidence']} |")
    else:
        L.append("No weakness met the reporting rules.")
    L.append("")
    if f["verified_invariances"]:
        inv = {}
        for v in f["verified_invariances"]:
            inv.setdefault(v["transform"], []).append(v["detector"])
        L.append("**Container invariance checks** (decoded pixels identical, every score identical; "
                 "this shows the detector ignores the file container and the dataset's RGBA/metadata "
                 "class confound — it is not robustness evidence): " +
                 "; ".join(f"`{t}`: {', '.join(ds_)}" for t, ds_ in inv.items()))
        L.append("")
    if f["observations"]:
        L.append("**Observations** (not weaknesses):")
        for o in f["observations"]:
            L.append(f"- `{o['detector']}` / {o['algorithm']} × `{o['transform']}`: {o['evidence']}")
        L.append("")
    if f["payload_invalidating"]:
        L.append("**Payload-invalidating transforms** (fewer than half the stego copies keep a valid "
                 "payload; lost detection is expected there and those copies are not counted as "
                 "positives): " + ", ".join(f"`{t}`" for t in f["payload_invalidating"]))
        L.append("")
    L += ["Rules: see `app/robustness/report.py`. A CI is a paired bootstrap over cover groups.", ""]

    L += ["## 4. Payload integrity (stego copies)", "",
          "| Transform | Domain | n | preserved | altered (intact) | altered (corrupted) | destroyed | "
          "mean BER | mean retained |",
          "|---|---|---|---|---|---|---|---|---|"]
    agg = {}
    for s in results["payload_status"]:
        a = agg.setdefault(s["transform"], {"domain": s["domain"], "n": 0, "ber": [], "ret": [],
                                            **{k: 0 for k in STATUS_KEYS}})
        a["n"] += s["n"]
        for k in STATUS_KEYS:
            a[k] += s.get(k, 0)
        if s.get("mean_ber") is not None:
            a["ber"].append((s["mean_ber"], s["n"]))
        if s.get("mean_retained_fraction") is not None:
            a["ret"].append((s["mean_retained_fraction"], s["n"]))
    for t, a in agg.items():
        wavg = lambda xs: (sum(v * n for v, n in xs) / sum(n for _, n in xs)) if xs else None
        L.append(f"| `{t}` | {a['domain']} | {a['n']} | {a['preserved']} | {a['altered_intact']} | "
                 f"{a['altered_corrupted']} | {a['destroyed']} | {_fmt(wavg(a['ber']))} | "
                 f"{_fmt(wavg(a['ret']))} |")
    L += ["", "Per-family counts are in `robustness_results.json` → `payload_status`. "
          "BER is measured at the transform's corresponding positions; ~0.5 means random.", ""]

    L += ["## 5. PNG / spatial-domain robustness matrix", "",
          "Δ payload-verified AUC vs the untouched copies of the same images (95% CI). "
          "Payload column: preserved / altered-intact / altered-corrupted / destroyed stego "
          "copies; only the first two are valid positives. `no valid positives` = no AUC.", ""]
    hdr = "| Transform | payload P/AI/AC/D | " + " | ".join(f"`{d}`" for d in spatial_dets) + " |"
    L += [hdr, "|" + "---|" * (2 + len(spatial_dets))]
    for t, st, cells in _matrix_rows(results, "spatial", spatial_dets):
        vals = []
        for d in spatial_dets:
            m = cells.get(d)
            if m is None:
                vals.append("–")
            elif m.get("auc_payload_verified") is None:
                vals.append("no valid positives")
            else:
                vals.append(f"{m['auc_payload_verified']:.3f} ({m.get('delta_auc_payload_verified', 0):+.3f}) "
                            f"{_ci(m.get('delta_auc_payload_verified_ci95'))}")
        L.append(f"| `{t}` | " + "/".join(str(st.get(k, 0)) for k in STATUS_KEYS) + " | "
                 + " | ".join(vals) + " |")
    L.append("")
    pairs = [(x["detector"], x["algorithm"]) for x in f["baseline_signal"]
             if x["assessable"] and x["algorithm"] != "all" and x["detector"] in spatial_dets]
    if pairs:
        L += ["### Per-family matrix (assessable detector × family pairs only)", "",
              "Clean covers vs that family's stego copies; payload-verified AUC (Δ, 95% CI).", "",
              "| Transform | " + " | ".join(f"`{d}` / {fam}" for d, fam in pairs) + " |",
              "|" + "---|" * (1 + len(pairs))]
        idx = {(m["transform"], m["detector"], _fam(m)): m for m in _by_any(results, "spatial")}
        for t in [m["transform"] for m in _by(results, "spatial") if m["detector"] == pairs[0][0]]:
            vals = []
            for d, fam in pairs:
                m = idx.get((t, d, fam))
                if m is None:
                    vals.append("–")
                elif m.get("auc_payload_verified") is None:
                    vals.append("no valid positives")
                else:
                    vals.append(f"{m['auc_payload_verified']:.3f} ({m.get('delta_auc_payload_verified', 0):+.3f}) "
                                f"{_ci(m.get('delta_auc_payload_verified_ci95'))} · TPR "
                                f"{_fmt(m['tpr_payload_present'], 1)}%")
            L.append(f"| `{t}` | " + " | ".join(vals) + " |")
        L.append("")
    for d in spatial_dets:
        ok, why = _informative(results, d)
        L += [f"### `{d}`, all families pooled ({'baseline signal: ' + why if ok else 'NOT ASSESSABLE: ' + why})", "",
              "| Transform | AUC nominal | AUC payload-verified | FPR clean % | TPR payload-present % | "
              "flag rate payload-invalid % | mean shift clean | mean shift stego | flips % | errors |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for m in _by(results, "spatial"):
            if m["detector"] != d:
                continue
            L.append(f"| `{m['transform']}` | {_fmt(m['auc_nominal'])} | {_fmt(m['auc_payload_verified'])} | "
                     f"{_fmt(m['fpr_clean'], 1)} | {_fmt(m['tpr_payload_present'], 1)} | "
                     f"{_fmt(m['flag_rate_payload_invalid'], 1)} | {_fmt(m.get('mean_score_shift_clean'))} | "
                     f"{_fmt(m.get('mean_score_shift_stego'))} | {_fmt(m.get('prediction_flip_rate'), 1)} | "
                     f"{m['errors']} |")
        L.append("")

    jm = _by(results, "jpeg")
    L += ["## 6. JPEG-domain inputs (separate; not JPEG steganalysis)", "",
          "These are JPEG re-encodings of PNG covers and PNG-LSB stego files. Section 4 shows "
          "whether any payload survived; where it did not, every copy is effectively a clean "
          "JPEG. Spatial detectors here read decoded JPEG pixels with thresholds frozen on PNG "
          "validation data (cross-domain). `dct_histogram` recomputes a float DCT from decoded "
          "pixels rather than reading stored quantised coefficients, so its flag rate on these "
          "payload-free JPEGs is a false-alarm measurement only.", ""]
    if jm:
        L += ["| Transform | Detector | AUC nominal | FPR clean % | flag rate payload-invalid % | "
              "flag rate all copies % | mean shift clean (vs PNG) |", "|---|---|---|---|---|---|---|"]
        for m in jm:
            n = m["n_images"]
            flagged_all = None
            if m["fpr_clean"] is not None and m["tpr_nominal"] is not None and n:
                flagged_all = (m["fpr_clean"] * m["n_clean"] + m["tpr_nominal"] * m["n_stego"]) / n
            L.append(f"| `{m['transform']}` | `{m['detector']}` | {_fmt(m['auc_nominal'])} | "
                     f"{_fmt(m['fpr_clean'], 1)} | {_fmt(m['flag_rate_payload_invalid'], 1)} | "
                     f"{_fmt(flagged_all, 1)} | {_fmt(m.get('mean_score_shift_clean'))} |")
    else:
        L.append("No JPEG transforms were run.")
    L += ["", "## 7. Limitations", "",
          "- One dataset family (sequential spatial LSB script payloads in 512×512 PNG); "
          "no adaptive (WOW/S-UNIWARD/HILL) or JPEG-domain embedding.",
          "- Thresholds were frozen on validation data for the untransformed PNG distribution "
          "and are not re-tuned per transform (deliberately).",
          "- `altered (intact)` means >= 99% of the surviving payload bits are exact but not "
          "sequentially extractable (displaced/truncated); it remains a valid positive. "
          "`altered (corrupted)` copies keep only residual correlation and are excluded.",
          "- Payload extent is the last cover/stego LSB difference; trailing message bits that "
          "coincide with the cover are not counted.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def write_dashboard(results: Dict, path: Path) -> None:
    """Self-contained static HTML (no scripts, no external assets)."""
    dets = [d for d in results["config"]["detectors"] if d != "dct_histogram"]
    f = classify_weaknesses(results)
    e = html.escape

    def cell(m):
        if m is None:
            return '<td class="na">–</td>'
        if m.get("auc_payload_verified") is None:
            return '<td class="destroyed" title="no valid stego positives remain">no valid positives</td>'
        delta = m.get("delta_auc_payload_verified") or 0.0
        ci = m.get("delta_auc_payload_verified_ci95")
        cls = "same"
        if ci and ci[1] < 0:
            cls = "worse"
        elif ci and ci[0] > 0:
            cls = "better"
        return (f'<td class="{cls}"><b>{m["auc_payload_verified"]:.3f}</b>'
                f'<small>Δ {delta:+.3f} {e(_ci(ci))}</small>'
                f'<small>FPR {_fmt(m["fpr_clean"], 1)}% · TPR {_fmt(m["tpr_payload_present"], 1)}%</small></td>')

    rows = []
    for t, st, cells in _matrix_rows(results, "spatial", dets):
        rows.append(f"<tr><th>{e(t)}</th><td class='status'>"
                    + " / ".join(str(st.get(k, 0)) for k in STATUS_KEYS) + "</td>"
                    + "".join(cell(cells[d]) for d in dets) + "</tr>")
    weak = "".join(f"<li><b>{e(w['kind'])}</b> — <code>{e(w['detector'])}</code> ({e(w['algorithm'])}) × "
                   f"<code>{e(w['transform'])}</code>: {e(w['evidence'])}</li>"
                   for w in f["weaknesses"]) or "<li>No weakness met the reporting rules.</li>"
    na = "".join(f"<li><code>{e(x['detector'])}</code>: {e(x['reason'])}</li>"
                 for x in f["not_assessable"])
    fams = ["all"] + _families(results)
    sig = {(x["detector"], x["algorithm"]): x for x in f["baseline_signal"]}
    sig_rows = "".join(
        f"<tr><th>{e(d)}</th>" + "".join(
            (f"<td class='{'better' if sig[(d, fam)]['assessable'] else 'na'}'>"
             f"{_fmt(sig[(d, fam)]['auc_original'])}</td>") if (d, fam) in sig else "<td>–</td>"
            for fam in fams) + "</tr>"
        for d in dets)
    pairs = [(x["detector"], x["algorithm"]) for x in f["baseline_signal"]
             if x["assessable"] and x["algorithm"] != "all" and x["detector"] in dets]
    idx = {(m["transform"], m["detector"], _fam(m)): m for m in _by_any(results, "spatial")}
    order = [t for t, _, _ in _matrix_rows(results, "spatial", dets)]
    fam_rows = "".join(
        f"<tr><th>{e(t)}</th>" + "".join(cell(idx.get((t, d, fam))) for d, fam in pairs) + "</tr>"
        for t in order) if pairs else ""
    obs = "".join(f"<li><code>{e(o['detector'])}</code> ({e(o['algorithm'])}) × <code>{e(o['transform'])}</code>: "
                  f"{e(o['evidence'])}</li>" for o in f["observations"])
    jrows = "".join(
        f"<tr><th>{e(m['transform'])}</th><td>{e(m['detector'])}</td><td>{_fmt(m['auc_nominal'])}</td>"
        f"<td>{_fmt(m['fpr_clean'], 1)}</td><td>{_fmt(m['flag_rate_payload_invalid'], 1)}</td></tr>"
        for m in _by(results, "jpeg"))
    ds = results["dataset"]
    sr = results["models"].get("srnet", {})
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Robustness dashboard</title>
<style>
:root{{--bg:#fbfaf8;--fg:#1d1d1b;--muted:#6b6a66;--line:#e2e0db;--card:#fff;--bad:#f6d5d1;--good:#d6ecd9;--neutral:#f1efe9;--gone:#e7e3f3}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151514;--fg:#ecebe7;--muted:#a3a19b;--line:#33322f;--card:#1e1e1c;--bad:#5a2c27;--good:#24452b;--neutral:#2a2926;--gone:#36304a}}}}
body{{margin:0;padding:24px 16px;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,sans-serif}}
main{{max-width:1200px;margin:auto}} h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:28px 0 8px}}
.muted{{color:var(--muted)}} .card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 16px}}
.scroll{{overflow-x:auto}} table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{border-bottom:1px solid var(--line);padding:6px 8px;text-align:left;vertical-align:top}}
td small{{display:block;color:var(--muted)}} .worse{{background:var(--bad)}} .better{{background:var(--good)}}
.same{{background:var(--neutral)}} .destroyed{{background:var(--gone);color:var(--muted)}} code{{font-size:12px}}
</style></head><body><main>
<h1>StegoShield robustness dashboard</h1>
<p class="muted">{e(results['created_utc'])} · split {e(ds['split'])} · {ds['n_cover_groups']} cover groups ·
{ds['n_images']} images · seed {results['config']['seed']} · SRNet sha256 {e(str(sr.get('sha256', 'not used'))[:16])}</p>
<div class="card"><b>Scope.</b> Transformed copies of held-out PNG test images; payload verified per copy.
PNG and JPEG results are separate. JPEG-domain steganalysis is not evaluated (no JPEG stego data, no checkpoint).</div>
<p class="muted">Pixel transforms (resize, crop, colour, JPEG) are applied to the RGB decode of both classes and saved with identical settings; container transforms keep the source container and are invariance checks only.</p>
<h2>Measured weaknesses</h2><div class="card"><ul>{weak}</ul>
{('<p><b>Not assessable with all families pooled</b> (see the baseline-signal table):</p><ul>' + na + '</ul>') if na else ''}</div>
{('<p><b>Observations</b> (not weaknesses):</p><ul>' + obs + '</ul>') if obs else ''}
<h2>Baseline signal — original-copy AUC</h2>
<p class="muted">Green: assessable (AUC &ge; {MIN_BASELINE_AUC}; SRNet also needs a validated checkpoint). Verdicts are issued only there.</p>
<div class="scroll"><table><thead><tr><th>Detector</th>{''.join(f'<th>{e(x)}</th>' for x in fams)}</tr></thead>
<tbody>{sig_rows}</tbody></table></div>
{('<h2>Per-family matrix — assessable pairs only</h2><div class="scroll"><table><thead><tr><th>Transform</th>' + ''.join(f'<th>{e(d)} / {e(fam)}</th>' for d, fam in pairs) + '</tr></thead><tbody>' + fam_rows + '</tbody></table></div>') if pairs else ''}
<h2>PNG / spatial matrix, families pooled — payload-verified AUC (Δ vs original, 95% CI)</h2>
<p class="muted">Payload column: preserved / altered-intact / altered-corrupted / destroyed stego copies (first two are valid positives). Red: CI entirely below 0.</p>
<div class="scroll"><table><thead><tr><th>Transform</th><th>Payload P/AI/AC/D</th>{''.join(f'<th>{e(d)}</th>' for d in dets)}</tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<h2>JPEG-domain copies (not JPEG steganalysis)</h2>
<div class="scroll"><table><thead><tr><th>Transform</th><th>Detector</th><th>AUC nominal</th><th>FPR clean %</th>
<th>Flag rate, payload invalid %</th></tr></thead><tbody>{jrows or '<tr><td colspan=5>none</td></tr>'}</tbody></table></div>
<p class="muted">Full provenance: robustness_results.json · per-image rows: per_image.csv</p>
</main></body></html>"""
    path.write_text(doc, encoding="utf-8")
