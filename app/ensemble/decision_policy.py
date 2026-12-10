"""
Final-verdict decision policy: STEGO_DETECTED, CLEAN ("NO STEGO DETECTED") or UNCERTAIN.

What the inputs are (none is a calibrated probability)
------------------------------------------------------
  classical          rule-based consensus vote in {0, 0.5, 1}; an ordinal vote.
  spatial_dl         SRNet softmax output of the most suspicious 256 px tile (max over
                     tiles). Softmax of logits, so it lies in [0, 1], but it is uncalibrated
                     and the max over tiles shifts clean scores upward.
  jpeg_dl            softmax output; no trained checkpoint exists.
  payload_structure  text evidence E, a log10 likelihood ratio statistic (not a probability).
  confidence         0.6 * spatial + 0.4 * classical (hand-set weights): a heuristic
                     decision score. It is the only score the band below is applied to.

Policy (evaluated in this order; `decide` returns every reason, not only the first)
-----------------------------------------------------------------------------------
  1. Payload-structure rule: E >= payload_evidence_threshold -> STEGO_DETECTED.
     A sufficient rule for this dataset's embedding; it can only raise the verdict.
  2. Blocking conditions -> UNCERTAIN, each with a reason code:
       detector_unavailable   a required branch has no usable score (no checkpoint,
                              failure, excluded); the band thresholds were fitted for the
                              full score, so a partial score is not compared with them.
       non_finite_score       a required branch or the combined score is NaN/inf/out of range.
       unsupported_input      input outside the validated scope (JPEG; smaller than the
                              model window, whose tiles are then nearest-enlarged; a pixel
                              grid showing nearest-neighbour or bilinear x2 upscaling,
                              app/ensemble/resampling.py).
       policy_not_validated   the thresholds were fitted for a different spatial checkpoint.
     A payload-structure failure blocks only CLEAN: it removes the check that could
     still raise the verdict, but not the evidence behind a STEGO band decision.
  3. Score band on `confidence`:
       confidence >= stego_threshold   -> STEGO_DETECTED
       confidence <  clean_threshold   -> CLEAN
       otherwise                       -> UNCERTAIN (borderline_score)
     With `band_decides_stego` false ("abstain-v3"), a band STEGO_DETECTED becomes UNCERTAIN
     (band_only_evidence): STEGO_DETECTED then needs the payload-structure rule. On clean
     images from outside the training dataset the band alone was wrong in about a quarter of
     its STEGO calls (tools/compare_false_alarm_fixes.py, docs/decision_policy.md section 10).
  4. Secondary trigger (optional; off unless `secondary_trigger_threshold` is set):
       a CLEAN outcome becomes UNCERTAIN (secondary_model_flag) when the second spatial
       model (robust SRNet, report-only) scores >= the threshold. It never produces
       STEGO_DETECTED and never changes STEGO or UNCERTAIN outcomes. Applied only when the
       loaded second model matches `secondary_model_sha256`; otherwise it is skipped with
       a caution. The threshold is fitted on validation clean images
       (tools/fit_secondary_trigger.py) to bound how many clean images it withholds.
  5. JPEG rule (optional; off unless `jpeg_stego_threshold` / `jpeg_clean_threshold` are set,
     "abstain-v4"): a JPEG inside `jpeg_scope` (grayscale, exact IJG quality 75, 512 x 512,
     scored by the DCTR model `jpeg_model_sha256`) is decided by the DCTR score alone, before
     the rules above: < jpeg_clean_threshold -> CLEAN, otherwise UNCERTAIN; >= the STEGO line
     gives STEGO_DETECTED only with `jpeg_decides_stego` true. Any other JPEG stays
     UNCERTAIN (unsupported_input, with the reasons). Thresholds: tools/fit_jpeg_verdict.py.

Thresholds
----------
Without a policy file the band is the legacy hand-set 0.55 / 0.35. A policy file written by
tools/evaluate_decision_policy.py holds thresholds fitted on VALIDATION data only:
  stego_threshold = smallest t with (1 + #clean >= t) / (n_clean + 1) <= alpha
  clean_threshold = largest  t with (1 + #stego <  t) / (n_stego + 1) <= beta
i.e. class-conditional false-alarm and miss rates with a conformal (n + 1) correction.
They do not depend on the class mix of the validation set. The payload rule is ignored
while fitting, so CLEAN never relies on the dataset-specific payload check. The rates are
properties of the validation set, not a per-image probability of error.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from dataclasses import asdict, dataclass, field, replace

from app.ensemble.resampling import PATTERN_DESCRIPTIONS

LEGACY_STEGO_THRESHOLD = 0.55
LEGACY_UNCERTAIN_THRESHOLD = 0.35
DEFAULT_PAYLOAD_EVIDENCE_THRESHOLD = 5.0
# Upscaling-check threshold, chosen on validation data only (tools/evaluate_resampling_check.py,
# reports/resampling_check/): the smallest 0.01 step above every val genuine image's score.
DEFAULT_RESAMPLING_THRESHOLD = 0.91  # val genuine max 0.900 (clean 07355), 0 / 8,000 flagged
LEGACY_SOURCE = "legacy hand-set band (2026-10-07); not fitted or calibrated"

STEGO, CLEAN, UNCERTAIN = "STEGO_DETECTED", "CLEAN", "UNCERTAIN"

# Reason codes. Messages are written for the dashboard and the report.
BORDERLINE_SCORE = "borderline_score"
DETECTOR_UNAVAILABLE = "detector_unavailable"
NON_FINITE_SCORE = "non_finite_score"
UNSUPPORTED_INPUT = "unsupported_input"
POLICY_NOT_VALIDATED = "policy_not_validated"
SECONDARY_MODEL_FLAG = "secondary_model_flag"
SECONDARY_NOT_VALIDATED = "secondary_not_validated"
BAND_ONLY_EVIDENCE = "band_only_evidence"
JPEG_DETECTOR_ONLY = "jpeg_detector_only"
REASON_CODES = (BORDERLINE_SCORE, DETECTOR_UNAVAILABLE, NON_FINITE_SCORE, UNSUPPORTED_INPUT,
                POLICY_NOT_VALIDATED, SECONDARY_MODEL_FLAG, SECONDARY_NOT_VALIDATED,
                BAND_ONLY_EVIDENCE, JPEG_DETECTOR_ONLY)

REASON_TITLES = {
    BORDERLINE_SCORE: "Borderline score",
    DETECTOR_UNAVAILABLE: "Detector unavailable",
    NON_FINITE_SCORE: "Invalid detector output",
    UNSUPPORTED_INPUT: "Unsupported input",
    POLICY_NOT_VALIDATED: "Thresholds not validated for this model",
    SECONDARY_MODEL_FLAG: "Second model flagged the image",
    SECONDARY_NOT_VALIDATED: "Second-model trigger not validated for this model",
    BAND_ONLY_EVIDENCE: "Detector score alone, no payload evidence",
    JPEG_DETECTOR_ONLY: "JPEG result rests on one detector",
}

BRANCH_LABELS = {"classical": "statistical analysis", "spatial_dl": "spatial deep model",
                 "jpeg_dl": "JPEG deep model", "payload_structure": "payload-structure check"}

POLICY_FILE_ENV = "STEGOSHIELD_DECISION_POLICY_FILE"
DEFAULT_POLICY_FILE = "models/decision_policy.json"
POLICY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class DecisionPolicy:
    name: str = "abstain-v1 (legacy band)"
    stego_threshold: float | None = LEGACY_STEGO_THRESHOLD   # None: the band never says STEGO
    clean_threshold: float | None = LEGACY_UNCERTAIN_THRESHOLD  # None: the band never says CLEAN
    thresholds_source: str = LEGACY_SOURCE
    required_branches: tuple = ("spatial_dl", "classical")
    payload_override: bool = True
    payload_evidence_threshold: float = DEFAULT_PAYLOAD_EVIDENCE_THRESHOLD
    # CLEAN needs a completed payload-structure check (when the override is enabled).
    require_payload_check: bool = True
    abstain_on_unsupported_input: bool = True
    min_image_side: int = 256
    # Upscaled-input check (part of the input scope; off when abstain_on_unsupported_input is).
    abstain_on_resampled_input: bool = True
    resampling_threshold: float = DEFAULT_RESAMPLING_THRESHOLD
    # sha256 of the spatial checkpoint the thresholds were fitted for; None = not tied.
    spatial_model_sha256: str | None = None
    # Validation facts recorded when fitting (alpha, beta, counts, rates). Informational.
    validation: dict = field(default_factory=dict)
    # Optional UNCERTAIN-only trigger from a second spatial model (robust SRNet). None = off.
    secondary_trigger_threshold: float | None = None
    secondary_model_sha256: str | None = None
    secondary_validation: dict = field(default_factory=dict)
    # False: the score band alone never reports STEGO_DETECTED; it becomes UNCERTAIN
    # (band_only_evidence) and STEGO_DETECTED needs the payload-structure rule. True keeps the
    # earlier behaviour, so policy files without the field load unchanged.
    band_decides_stego: bool = True
    # Evidence for the band_decides_stego choice (independent clean images). Informational.
    band_stego_validation: dict = field(default_factory=dict)
    # JPEG rule ("abstain-v4"): for a JPEG inside `jpeg_scope`, the display-only DCTR score
    # decides instead of the pixel branches. None = off (JPEGs stay UNCERTAIN, as in v3).
    jpeg_stego_threshold: float | None = None
    jpeg_clean_threshold: float | None = None
    jpeg_model_sha256: str | None = None     # the DCTR model the thresholds were fitted for
    jpeg_scope: dict = field(default_factory=dict)   # {"mode", "quality", "width", "height"}
    jpeg_validation: dict = field(default_factory=dict)
    # False: a DCTR score at or above jpeg_stego_threshold gives UNCERTAIN (band_only_evidence),
    # never STEGO_DETECTED; the JPEG rule can then only say CLEAN. Clean JPEGs from outside
    # ALASKA crossed the STEGO line about 10x as often as ALASKA's own (docs/jpeg_dctr.md).
    jpeg_decides_stego: bool = True
    # More JPEG rules ("abstain-v5"): each {name, detector 'dctr'|'cnn', model_sha256, scope, by_quality
    # {QF: {stego, clean}}, decides_stego, stego_qualities, validation, why_no_stego, source}. They are
    # tried in order before the flat rule above; the first whose scope fits the file decides.
    jpeg_rules: list = field(default_factory=list)

    def __post_init__(self):
        for name in ("stego_threshold", "clean_threshold"):
            value = getattr(self, name)
            if value is not None and not (isinstance(value, (int, float))
                                          and not isinstance(value, bool)
                                          and math.isfinite(value) and 0.0 <= value <= 1.0001):
                raise ValueError(f"{name} must be a finite number in [0, 1] or None, got {value!r}")
        if (self.stego_threshold is not None and self.clean_threshold is not None
                and self.clean_threshold > self.stego_threshold):
            raise ValueError("clean_threshold must not exceed stego_threshold")
        if not (math.isfinite(self.payload_evidence_threshold) and self.payload_evidence_threshold > 0):
            raise ValueError("payload_evidence_threshold must be a positive finite number")
        if not isinstance(self.band_decides_stego, bool):
            raise ValueError(f"band_decides_stego must be true or false, got {self.band_decides_stego!r}")
        if int(self.min_image_side) < 1:
            raise ValueError("min_image_side must be >= 1")
        if not isinstance(self.jpeg_decides_stego, bool):
            raise ValueError(f"jpeg_decides_stego must be true or false, got {self.jpeg_decides_stego!r}")
        if not isinstance(self.jpeg_rules, list):
            raise ValueError("jpeg_rules must be a list")
        for rule in self.jpeg_rules:
            _check_jpeg_rule(rule)
        jt = (self.jpeg_stego_threshold, self.jpeg_clean_threshold)
        if (jt[0] is None) != (jt[1] is None):
            raise ValueError("jpeg_stego_threshold and jpeg_clean_threshold must be set together")
        if jt[0] is not None:
            for v in jt:
                if not (isinstance(v, (int, float)) and not isinstance(v, bool)
                        and math.isfinite(v) and 0.0 <= v <= 1.0001):
                    raise ValueError(f"JPEG thresholds must be finite numbers in [0, 1], got {v!r}")
            if jt[1] > jt[0]:
                raise ValueError("jpeg_clean_threshold must not exceed jpeg_stego_threshold")
            if not (isinstance(self.jpeg_scope, dict) and self.jpeg_scope):
                raise ValueError("a JPEG rule needs jpeg_scope (mode, quality, width, height)")
        t = self.secondary_trigger_threshold
        if t is not None and not (isinstance(t, (int, float)) and not isinstance(t, bool)
                                  and math.isfinite(t) and 0.0 < t <= 1.0):
            raise ValueError(f"secondary_trigger_threshold must be in (0, 1] or None, got {t!r}")
        r = self.resampling_threshold
        if not (isinstance(r, (int, float)) and not isinstance(r, bool)
                and math.isfinite(r) and 0.0 < r <= 1.0):
            raise ValueError(f"resampling_threshold must be a finite number in (0, 1], got {r!r}")
        if (self.validation or {}).get("fit_mode") == "policy" and not (
                self.payload_override and self.require_payload_check):
            # Those thresholds were fitted with the payload rule deciding part of the stego
            # images; without it their miss rate is not what was validated (60% on test).
            raise ValueError("thresholds fitted with the payload-structure rule counted need "
                             "payload_override and require_payload_check; refit with "
                             "--fit_mode band to run without the rule")
        object.__setattr__(self, "required_branches", tuple(self.required_branches))

    def band(self, score: float) -> str:
        if self.stego_threshold is not None and score >= self.stego_threshold:
            return STEGO
        if self.clean_threshold is not None and score < self.clean_threshold:
            return CLEAN
        return UNCERTAIN

    def to_dict(self) -> dict:
        d = asdict(self)
        d["required_branches"] = list(self.required_branches)
        d["schema_version"] = POLICY_SCHEMA_VERSION
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "DecisionPolicy":
        known = {f for f in cls.__dataclass_fields__}
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(**kwargs)


def legacy_policy() -> DecisionPolicy:
    """The band in force before this policy existed: no abstention for missing inputs."""
    return DecisionPolicy(name="legacy", abstain_on_unsupported_input=False, required_branches=(),
                          require_payload_check=False)


def _finite_unit(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and 0.0 <= f <= 1.0 else None


def _reason(code, message, blocks, branch=None):
    r = {"code": code, "title": REASON_TITLES[code], "message": message, "blocks": list(blocks)}
    if branch:
        r["branch"] = branch
    return r


JPEG_DETECTORS = {"dctr": "DCTR", "cnn": "JPEG CNN"}
_DCTR_NO_STEGO_WHY = (
    "on clean JPEGs from outside its training data (COCO and DIV2K photos converted to the same "
    "grayscale quality-75 512 px format) about 1 in 10 crossed that line, against under 1 in 100 "
    "on its own test images")


def _check_jpeg_rule(rule) -> None:
    """Raise ValueError when a `jpeg_rules` entry is malformed."""
    if not isinstance(rule, dict):
        raise ValueError(f"a JPEG rule must be an object, got {type(rule).__name__}")
    if not (isinstance(rule.get("name"), str) and rule["name"]):
        raise ValueError("a JPEG rule needs a name")
    if rule.get("detector") not in JPEG_DETECTORS:
        raise ValueError(f"JPEG rule {rule['name']!r}: detector must be one of {sorted(JPEG_DETECTORS)}")
    if not (isinstance(rule.get("scope"), dict) and rule["scope"]):
        raise ValueError(f"JPEG rule {rule['name']!r} needs a scope")
    if not isinstance(rule.get("decides_stego", False), bool):
        raise ValueError(f"JPEG rule {rule['name']!r}: decides_stego must be true or false")

    def line(v, what):
        if not (isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and 0.0 <= v <= 1.0001):
            raise ValueError(f"JPEG rule {rule['name']!r}: {what} must be a finite number in [0, 1], got {v!r}")

    by = rule.get("by_quality")
    if by:
        for q, lines in by.items():
            if not (isinstance(q, str) and q.isdigit() and isinstance(lines, dict)):
                raise ValueError(f"JPEG rule {rule['name']!r}: by_quality keys are JPEG qualities")
            line(lines.get("stego"), f"QF{q} stego line")
            line(lines.get("clean"), f"QF{q} clean line")
            if lines["clean"] > lines["stego"]:
                raise ValueError(f"JPEG rule {rule['name']!r}: QF{q} clean line must not exceed the stego line")
        sq = rule.get("stego_qualities")
        if sq is not None and not (isinstance(sq, list) and all(str(q) in by for q in sq)):
            raise ValueError(f"JPEG rule {rule['name']!r}: stego_qualities must be listed in by_quality")
    else:
        line(rule.get("stego"), "stego line")
        line(rule.get("clean"), "clean line")
        if rule["clean"] > rule["stego"]:
            raise ValueError(f"JPEG rule {rule['name']!r}: clean line must not exceed the stego line")


def _jpeg_rules(policy: DecisionPolicy) -> list:
    """All JPEG rules in the order they are tried: `jpeg_rules`, then the flat DCTR rule."""
    rules = [dict(r, decides_stego=bool(r.get("decides_stego", False))) for r in policy.jpeg_rules]
    if policy.jpeg_stego_threshold is not None:
        rules.append({"name": "DCTR (grayscale quality 75)", "detector": "dctr",
                      "model_sha256": policy.jpeg_model_sha256, "scope": policy.jpeg_scope,
                      "stego": policy.jpeg_stego_threshold, "clean": policy.jpeg_clean_threshold,
                      "decides_stego": policy.jpeg_decides_stego, "stego_qualities": None,
                      "validation": policy.jpeg_validation, "why_no_stego": _DCTR_NO_STEGO_WHY,
                      "source": "ALASKA validation split (tools/fit_jpeg_verdict.py)"})
    return rules


def _as_list(v) -> list:
    return list(v) if isinstance(v, (list, tuple)) else [v]


def _scope_text(rule: dict) -> str:
    s = rule["scope"]
    modes = _as_list(s.get("mode", "RGB"))
    colour = "grayscale" if modes == ["L"] else "colour"
    qs = [int(q) for q in _as_list(s["quality"])] if "quality" in s else []
    q = (" quality " + " / ".join(str(x) for x in qs)) if qs else ""
    size = f" {s['width']} px" if s.get("width") else ""
    return f"{colour}{q}{size} JPEGs".replace("quality 75 512 px", "quality-75 512 px")


def _rule_problems(rule: dict, j: dict | None) -> list:
    """Why this JPEG rule cannot decide the file (empty list = it can)."""
    label = JPEG_DETECTORS[rule["detector"]]
    if not isinstance(j, dict) or _finite_unit(j.get("score")) is None:
        return [f"no {label} score is available for this file"]
    problems = []
    if rule.get("model_sha256") and j.get("model_sha256") != rule["model_sha256"]:
        problems.append(f"the loaded {label} model is not the one the thresholds were fitted for")
    s = rule["scope"]
    if "mode" in s:
        modes = _as_list(s["mode"])
        if j.get("mode") not in modes:
            problems.append(f"colour mode {j.get('mode')!r} (validated: grayscale 'L' only)" if modes == ["L"]
                            else f"colour mode {j.get('mode')!r} (validated: {', '.join(repr(m) for m in modes)})")
    if "quality" in s:
        qs = [int(q) for q in _as_list(s["quality"])]
        if not (j.get("quality") in qs and j.get("quality_exact") is True):
            wanted = " or ".join(str(q) for q in qs)
            problems.append(f"JPEG quality {j.get('quality')}"
                            + ("" if j.get("quality_exact") else " (non-standard quantisation tables)")
                            + f" (validated: standard quality {wanted} only)")
    if "sampling" in s and j.get("sampling") != s["sampling"]:
        problems.append(f"chroma sampling {j.get('sampling')} (validated: {s['sampling']} only)")
    for k in ("width", "height"):
        if k in s and j.get(k) != s[k]:
            problems.append(f"{k} {j.get(k)} px (validated: {s[k]} px)")
    return problems


def _rule_lines(rule: dict, quality) -> tuple:
    """(stego line, clean line) of the rule for this JPEG quality."""
    by = rule.get("by_quality")
    if by:
        lines = by[str(quality)]
        return lines["stego"], lines["clean"]
    return rule["stego"], rule["clean"]


def _decide_jpeg(policy: DecisionPolicy, rule: dict, j: dict, jpeg_rule: dict) -> dict:
    """The decision block for a JPEG inside a rule's validated scope: the detector score decides."""
    score = _finite_unit(j.get("score"))
    hi, lo = _rule_lines(rule, j.get("quality"))
    label = JPEG_DETECTORS[rule["detector"]]
    code = f"jpeg_{rule['detector']}"
    sq = rule.get("stego_qualities")
    may_flag = bool(rule["decides_stego"]) and (sq is None or int(j.get("quality")) in [int(q) for q in sq])
    band = STEGO if score >= hi else (CLEAN if score < lo else UNCERTAIN)
    verdict = band
    reasons = []
    if band == STEGO and not may_flag:
        verdict = UNCERTAIN
        why = rule.get("why_no_stego") or "the evidence required before this detector may report STEGO is not met"
        reasons.append(_reason(BAND_ONLY_EVIDENCE, (
            f"The JPEG detector score {score} is at or above its STEGO line {hi}, but {why}. A high "
            "JPEG score alone is therefore reported for review instead of STEGO DETECTED."),
            (STEGO,), code))
        reasons[0]["blocking"] = True
    elif verdict == UNCERTAIN:
        reasons.append(_reason(BORDERLINE_SCORE, (
            f"The JPEG detector score {score} lies in the uncertainty region (from {lo} up to "
            f"{hi}); neither outcome is supported strongly enough."), (STEGO, CLEAN)))
        reasons[0]["blocking"] = True
    else:
        if rule["detector"] == "dctr":
            note = ("This JPEG result comes from one detector (DCTR + logistic regression) and its "
                    "thresholds were validated only on ALASKA grayscale quality-75 JPEGs with "
                    "J-UNIWARD, UERD and nsF5 at 0.4 bpnzAC. Hidden data made with other embedding "
                    "methods, smaller payloads or other image sources was not measured and can score "
                    "below the line.")
        else:
            note = ("This JPEG result comes from one detector (an EfficientNet network) and its "
                    "lines were validated on ALASKA2 colour JPEGs (JMiPOD, J-UNIWARD, UERD) and "
                    "checked on clean images from other sources. Hidden data made with other "
                    "embedding methods, smaller payloads or other image sources was not measured "
                    "and can score below the line.")
        reasons.append(_reason(JPEG_DETECTOR_ONLY, note, ()))
        reasons[0]["blocking"] = False
    jpeg_rule.update(applied=True, score=score, decides_stego=may_flag, rule=rule["name"],
                     detector=rule["detector"], quality=j.get("quality"))
    return {
        "policy": policy.name, "verdict": verdict, "abstained": verdict == UNCERTAIN,
        "rule": (code if verdict != UNCERTAIN else "abstain" if band == STEGO else "score_band"),
        "band_verdict": band, "band_decides_stego": may_flag, "jpeg_rule": jpeg_rule,
        "score": score, "score_kind": f"JPEG detector score ({label}; not a probability)",
        "thresholds": {"stego_detected": hi, "clean_below": lo,
                       "source": rule.get("source") or "validation split (see jpeg_validation)"},
        "payload_override": {"enabled": False, "evidence": None,
                             "threshold": policy.payload_evidence_threshold, "fired": False},
        "input_checks": {"uniform_tiles": {"all_tiles_uniform": False},
                         "resampling": {"enabled": False, "checked": False, "score": None,
                                        "pattern": None, "threshold": policy.resampling_threshold,
                                        "flagged": False}},
        "secondary_trigger": {"enabled": False, "threshold": None, "score": None, "checked": False,
                              "validated_for_model": True, "fired": False, "validation": None},
        "reasons": reasons,
        "uncertainty_reasons": [r["code"] for r in reasons if r.get("blocking")],
        "validation": rule.get("validation") or None,
        "note": ("UNCERTAIN means the policy abstains. The validation rates are measured "
                 "class-conditional rates on held-out validation data; they are not a "
                 "probability that this particular result is wrong."),
    }


def decide(policy: DecisionPolicy, *, confidence, branch_scores: dict, branch_reasons: dict = None,
           payload: dict = None, is_jpeg: bool = False, image_size: dict = None,
           resampling: dict = None, spatial_not_applicable: str | None = None,
           spatial_model_sha256: str | None = None, secondary: dict = None,
           jpeg_dctr: dict = None, jpeg_cnn: dict = None) -> dict:
    """
    Apply `policy` to one image's detector outputs.

    Args:
        confidence: the fused heuristic score (None if it could not be formed).
        branch_scores: branch -> score used in fusion (None when the branch gave none).
        branch_reasons: branch -> why its score is missing (from fusion).
        payload: {"applicable", "available", "evidence", "error"} of payload_structure.
        is_jpeg / image_size ({"height", "width"}): used for the input-scope check.
        resampling: app.ensemble.resampling.resampling_evidence() of the pixel array, or None
            when it was not computed (then upscaling is not checked).
        spatial_not_applicable: why the spatial branch gave no score because the image has no
            tile it can assess (every tile near-uniform, app/spatial_dl/predict.py); None
            otherwise. Reported as unsupported_input, not as a missing detector.
        spatial_model_sha256: checkpoint actually loaded (for policy_not_validated).
        secondary: {"score", "model_sha256"} of the second spatial model, or None when it is
            not installed / not run (then the secondary trigger is not checked).

        jpeg_dctr / jpeg_cnn: {"score", "model_sha256", "quality", "quality_exact", "mode",
            "width", "height", "sampling"} of the DCTR / CNN JPEG detector, or None. Used only
            by the JPEG rules.

    Returns the `decision` block of the API response.
    """
    branch_reasons = branch_reasons or {}
    payload = payload or {}
    reasons = []

    # --- JPEG rules (abstain-v4 / v5) -------------------------------------------------------
    rules = _jpeg_rules(policy)
    detectors = {"dctr": jpeg_dctr, "cnn": jpeg_cnn}
    jpeg_rule = {"enabled": bool(rules), "applied": False, "problems": []}
    if is_jpeg and rules:
        for rule in rules:
            found = _rule_problems(rule, detectors.get(rule["detector"]))
            if not found:
                return _decide_jpeg(policy, rule, detectors[rule["detector"]], jpeg_rule)
            jpeg_rule["problems"] += [f"{rule['name']}: {x}" for x in found] if len(rules) > 1 else found

    # --- Input scope -----------------------------------------------------------------------
    if policy.abstain_on_unsupported_input:
        if is_jpeg:
            why = " as a display-only score and does not decide the verdict."
            if jpeg_rule["problems"]:
                scopes = " or ".join(_scope_text(r) for r in rules)
                why = (f". It decides only {scopes}, and its rule did not apply here: "
                       + "; ".join(jpeg_rule["problems"]) + ".")
            reasons.append(_reason(UNSUPPORTED_INPUT, (
                "JPEG input: the pixel-domain verdict covers PNG/BMP embedding only, and "
                "decoding a JPEG does not preserve pixel LSBs, so neither outcome is supported. "
                "JPEG-specific evidence, when the DCTR JPEG detector is installed, is shown "
                "separately" + why), (STEGO, CLEAN)))
        size = image_size or {}
        h, w = size.get("height"), size.get("width")
        if isinstance(h, int) and isinstance(w, int) and min(h, w) < policy.min_image_side:
            reasons.append(_reason(UNSUPPORTED_INPUT, (
                f"The image is {w}x{h}, smaller than the {policy.min_image_side} px model "
                "window, so its tiles are enlarged by nearest-neighbour copying; nearest x2 "
                "upscaling raised the measured clean false-alarm rate from 0.5% to 28.5%."),
                (STEGO, CLEAN)))
    check_resampling = policy.abstain_on_unsupported_input and policy.abstain_on_resampled_input
    resampling = resampling or {}
    r_score = resampling.get("score")
    r_score = float(r_score) if (isinstance(r_score, (int, float)) and not isinstance(r_score, bool)
                                 and math.isfinite(r_score)) else None
    r_flagged = bool(check_resampling and r_score is not None
                     and r_score >= policy.resampling_threshold)
    if r_flagged:
        desc = PATTERN_DESCRIPTIONS.get(resampling.get("pattern"), "an upscaling pattern")
        reasons.append(_reason(UNSUPPORTED_INPUT, (
            f"The pixel grid shows {desc}; upscaling score {r_score:.3f} >= "
            f"{policy.resampling_threshold} along both axes. The detectors and thresholds were "
            "validated on images at their native resolution, and upscaling changes what each "
            "256 px model window contains (nearest x2 raised the measured clean false-alarm "
            "rate from 0.5% to 28.5%), so neither outcome is supported."), (STEGO, CLEAN)))
        reasons[-1]["check"] = "resampling"

    uniform = bool(spatial_not_applicable) and branch_scores.get("spatial_dl") is None
    if uniform and policy.abstain_on_unsupported_input:
        reasons.append(_reason(UNSUPPORTED_INPUT, (
            f"The spatial deep model has no evidence for this image: {spatial_not_applicable}. "
            "No validation image was like this, so the fitted thresholds do not cover a score "
            "without the spatial branch; only an embedded-text payload can still decide."),
            (STEGO, CLEAN), "spatial_dl"))
        reasons[-1]["check"] = "uniform_tiles"

    # --- Required detector outputs ---------------------------------------------------------
    for branch in policy.required_branches:
        raw = branch_scores.get(branch)
        label = BRANCH_LABELS.get(branch, branch)
        if raw is None and branch == "spatial_dl" and uniform and policy.abstain_on_unsupported_input:
            continue  # already explained by the uniform_tiles input-scope reason
        if raw is None:
            why = branch_reasons.get(branch) or "no score"
            reasons.append(_reason(DETECTOR_UNAVAILABLE, (
                f"The {label} produced no usable score ({why}). The thresholds were fitted "
                "for the full combined score, so a partial score is not compared with them."),
                (STEGO, CLEAN), branch))
        elif _finite_unit(raw) is None:
            reasons.append(_reason(NON_FINITE_SCORE, (
                f"The {label} returned {raw!r}, which is not a finite score in [0, 1]."),
                (STEGO, CLEAN), branch))

    conf = _finite_unit(confidence)
    if conf is None:
        reasons.append(_reason(NON_FINITE_SCORE, (
            f"The combined score {confidence!r} is missing or not a finite value in [0, 1]."),
            (STEGO, CLEAN)))

    payload_evidence = None
    if policy.payload_override and payload.get("applicable", True) is not False:
        ev = payload.get("evidence")
        try:
            ev = None if ev is None or isinstance(ev, bool) else float(ev)
        except (TypeError, ValueError):
            ev = None
        if payload.get("error") or ev is None or not math.isfinite(ev):
            detail = payload.get("error") or f"evidence {payload.get('evidence')!r} is not a finite number"
            if policy.require_payload_check:
                reasons.append(_reason(DETECTOR_UNAVAILABLE, (
                    f"The payload-structure check did not complete ({detail}), so the absence "
                    "of an embedded text payload was not checked. A STEGO DETECTED band result "
                    "is still reported; NO STEGO DETECTED is not."), (CLEAN,), "payload_structure"))
        else:
            payload_evidence = ev

    # Only meaningful when the spatial branch actually scored; otherwise detector_unavailable
    # already explains the abstention.
    if (policy.spatial_model_sha256 is not None and branch_scores.get("spatial_dl") is not None
            and spatial_model_sha256 != policy.spatial_model_sha256):
        reasons.append(_reason(POLICY_NOT_VALIDATED, (
            "The decision thresholds were fitted for spatial checkpoint "
            f"{policy.spatial_model_sha256[:12]}…, but "
            + (f"{spatial_model_sha256[:12]}… is loaded." if spatial_model_sha256 else
               "the loaded checkpoint could not be identified.")
            + " Score-band results are withheld until the policy is re-fitted on validation data."),
            (STEGO, CLEAN)))

    band = policy.band(conf) if conf is not None else None
    override_fired = (payload_evidence is not None
                      and payload_evidence >= policy.payload_evidence_threshold)
    # Conditions that rule out any score-band outcome (the score itself is not usable).
    hard = [r for r in reasons if STEGO in r["blocks"] and CLEAN in r["blocks"]]

    for r in reasons:
        r["blocking"] = False
    if override_fired:
        verdict, rule = STEGO, "payload_override"
    elif band is None or hard:
        verdict, rule = UNCERTAIN, "abstain"
        for r in hard:
            r["blocking"] = True
    elif band == UNCERTAIN:
        verdict, rule = UNCERTAIN, "score_band"
        lo, hi = policy.clean_threshold, policy.stego_threshold
        span = ("from " + (f"{lo}" if lo is not None else "0") + " up to "
                + (f"{hi}" if hi is not None else "1"))
        reasons.insert(0, _reason(BORDERLINE_SCORE, (
            f"The combined score {conf} lies in the uncertainty region ({span}); neither "
            "outcome is supported strongly enough."), (STEGO, CLEAN)))
        reasons[0]["blocking"] = True
    else:
        blocking = [r for r in reasons if band in r["blocks"]]
        if band == STEGO and not blocking and not policy.band_decides_stego:
            reasons.append(_reason(BAND_ONLY_EVIDENCE, (
                f"The combined detector score {conf} is at or above the STEGO threshold "
                f"{policy.stego_threshold}, but no embedded-payload evidence supports it. On "
                "clean photos, screenshots and web images from outside the training dataset, "
                "the score alone was wrong in about a quarter of such calls, so this result is "
                "reported for review instead of STEGO DETECTED."), (STEGO,)))
            blocking = [reasons[-1]]
        verdict, rule = (UNCERTAIN, "abstain") if blocking else (band, "score_band")
        for r in blocking:
            r["blocking"] = True

    # --- Secondary trigger: may only turn CLEAN into UNCERTAIN ----------------------------
    secondary = secondary or {}
    s_score = _finite_unit(secondary.get("score"))
    trigger_on = policy.secondary_trigger_threshold is not None
    s_validated = (not trigger_on or policy.secondary_model_sha256 is None
                   or secondary.get("model_sha256") == policy.secondary_model_sha256)
    s_fired = False
    if trigger_on and s_score is not None and not s_validated:
        reasons.append(_reason(SECONDARY_NOT_VALIDATED, (
            "The second-model trigger was fitted for checkpoint "
            f"{policy.secondary_model_sha256[:12]}…, but a different one is loaded; the "
            "trigger was not applied."), ()))
        reasons[-1]["blocking"] = False
    elif trigger_on and s_score is not None and s_score >= policy.secondary_trigger_threshold:
        s_fired = True
        if verdict == CLEAN:
            verdict, rule = UNCERTAIN, "secondary_trigger"
            reasons.append(_reason(SECONDARY_MODEL_FLAG, (
                f"The second spatial model (robust SRNet) scored {s_score:.4f} >= "
                f"{policy.secondary_trigger_threshold}. It was trained on moved, scattered, "
                "LSB-matching and encrypted payloads that the other checks can miss, so a "
                "NO STEGO DETECTED result is withheld for review. This trigger can never "
                "report STEGO DETECTED on its own."), (CLEAN,), "spatial_dl_robust"))
            reasons[-1]["blocking"] = True

    abstained = verdict == UNCERTAIN
    # Reasons with blocking=False did not change the outcome; they are kept as cautions.

    return {
        "policy": policy.name,
        "verdict": verdict,
        "abstained": abstained,
        "rule": rule,
        "band_verdict": band,
        "band_decides_stego": policy.band_decides_stego,
        "jpeg_rule": jpeg_rule,
        "score": conf,
        "score_kind": "heuristic decision score (not a probability)",
        "thresholds": {"stego_detected": policy.stego_threshold,
                       "clean_below": policy.clean_threshold,
                       "source": policy.thresholds_source},
        "payload_override": {"enabled": policy.payload_override,
                             "evidence": payload_evidence,
                             "threshold": policy.payload_evidence_threshold,
                             "fired": bool(override_fired)},
        "input_checks": {"uniform_tiles": {"all_tiles_uniform": uniform},
                         "resampling": {
            "enabled": check_resampling, "checked": r_score is not None, "score": r_score,
            "pattern": resampling.get("pattern") if r_score is not None else None,
            "threshold": policy.resampling_threshold, "flagged": r_flagged}},
        "secondary_trigger": {"enabled": trigger_on,
                              "threshold": policy.secondary_trigger_threshold,
                              "score": s_score, "checked": trigger_on and s_score is not None,
                              "validated_for_model": s_validated, "fired": s_fired,
                              "validation": policy.secondary_validation or None},
        "reasons": reasons,
        "uncertainty_reasons": [r["code"] for r in reasons if r.get("blocking")],
        "validation": policy.validation or None,
        "note": ("UNCERTAIN means the policy abstains. The validation rates are measured "
                 "class-conditional rates on held-out validation data; they are not a "
                 "probability that this particular result is wrong."),
    }


# --- Loading the configured policy -----------------------------------------------------------

_LOCK = threading.Lock()
_CACHE = {}


def policy_path(project_root: str) -> str:
    raw = os.environ.get(POLICY_FILE_ENV, "").strip() or DEFAULT_POLICY_FILE
    return raw if os.path.isabs(raw) else os.path.join(project_root, raw)


def load_policy(path: str) -> tuple[DecisionPolicy, str | None]:
    """
    Return (policy, problem). A missing file gives the legacy-band policy and no problem;
    an unreadable or invalid file gives the legacy-band policy and the problem text, so the
    service keeps answering with the documented defaults instead of failing.
    """
    try:
        stat = os.stat(path)
    except OSError:
        return DecisionPolicy(), None
    key = (path, stat.st_mtime_ns, stat.st_size)
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("schema_version") != POLICY_SCHEMA_VERSION:
                raise ValueError(f"unsupported schema_version {data.get('schema_version')!r}")
            result = (DecisionPolicy.from_dict(data), None)
        except Exception as e:  # invalid config never takes the service down
            result = (DecisionPolicy(), f"decision policy file could not be used ({e}); "
                                        "using the legacy hand-set band")
        _CACHE.clear()
        _CACHE[key] = result
        return result


def save_policy(policy: DecisionPolicy, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(policy.to_dict(), f, indent=2)
        f.write("\n")


_SHA_CACHE = {}


def file_sha256(path: str) -> str | None:
    """SHA-256 of a checkpoint, cached by (path, mtime, size)."""
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
    if key not in _SHA_CACHE:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _SHA_CACHE.clear()
        _SHA_CACHE[key] = h.hexdigest()
    return _SHA_CACHE[key]


def with_overrides(policy: DecisionPolicy, **changes) -> DecisionPolicy:
    return replace(policy, **changes)


def without_payload_rule(policy: DecisionPolicy) -> DecisionPolicy:
    """
    The same band and abstention conditions with the payload rule off, for diagnostics only
    (what the band alone would say). The validation record is dropped because it no longer
    describes this policy.
    """
    return replace(policy, payload_override=False, validation={},
                   name=policy.name + " [payload rule off; diagnostic]")
