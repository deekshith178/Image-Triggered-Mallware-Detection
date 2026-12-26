"""
Analysis records and downloadable reports for the image analysis API.

What this module keeps, and for how long (see docs/analysis_reports.md):

* In queued mode Redis temporarily holds uploads. PostgreSQL stores results and overlays.
  See docs/background.md for retention. The following details describe local memory mode.
* Each `POST /analyze` result is kept **in memory** for `RETENTION_SECONDS` (default 1 h,
  env `STEGOSHIELD_RETENTION_SECONDS`), at most `MAX_RECORDS` entries (default 50, env
  `STEGOSHIELD_REPORT_MAX_ENTRIES`), so its report can be downloaded. A restart clears it.
* Grad-CAM overlay PNGs under `app/explain/output/` are deleted once older than the same
  retention period.

Reports describe real detector outputs only. Nothing here computes a score; missing or
failed detectors are reported as such, and `confidence` is never labelled a probability.
"""

from __future__ import annotations

import hashlib
import html
import inspect
import json
import math
import os
import re
import secrets
import threading
import time
import unicodedata
from datetime import datetime, timezone

APP_NAME = "AI-Powered Image-Triggered Malware Detection"
API_VERSION = "1.0.0"
REPORT_SCHEMA_VERSION = 1

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _env_int(name: str, default: int, minimum: int) -> int:
    try:
        return max(minimum, int(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


RETENTION_SECONDS = _env_int("STEGOSHIELD_RETENTION_SECONDS", 3600, 60)
MAX_RECORDS = _env_int("STEGOSHIELD_REPORT_MAX_ENTRIES", 50, 1)

# Analysis IDs are generated here, never taken from the client. They double as Grad-CAM
# file names and report file names, so they are limited to [A-Za-z0-9_-].
ANALYSIS_ID_RE = re.compile(r"^req_[0-9]{13}_[0-9a-f]{12}$")
REPORT_NAME_RE = re.compile(r"^(req_[0-9]{13}_[0-9a-f]{12})\.(html|json|pdf)$")

VERDICT_LABELS = {
    "STEGO_DETECTED": "STEGO DETECTED",
    "CLEAN": "NO STEGO DETECTED",
    "UNCERTAIN": "UNCERTAIN",
}

NOT_PROOF_STATEMENT = (
    "Automated results are not conclusive forensic proof. This report records the outputs "
    "of statistical and machine-learning detectors at the time of analysis. It does not "
    "establish that hidden data is present or absent, or that any hidden content is "
    "malicious. Corroborate any finding by independent examination before relying on it.")

BRANCH_NAMES = {
    "classical": "Statistical analysis (Chi-square, RS, SPA; per-channel RS)",
    "spatial_dl": "Spatial deep model",
    "jpeg_dl": "JPEG deep model",
    "payload_structure": "Payload structure (prefix_lsb_text)",
}


def new_analysis_id() -> str:
    """Unique, filesystem-safe ID: millisecond timestamp plus 48 random bits."""
    return f"req_{int(time.time() * 1000):013d}_{secrets.token_hex(6)}"


def utc_now_iso(ts: float = None) -> str:
    dt = datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


# --- Upload metadata -------------------------------------------------------------------------

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
MAX_FILENAME_CHARS = 255


def sanitize_filename(name: str) -> str:
    """
    Display-only version of a client-supplied file name.

    The name is never used to build a path. Directory parts (either separator) are dropped,
    control characters removed and the length capped, so it is safe to show and to store.
    """
    name = unicodedata.normalize("NFC", name or "")
    name = re.split(r"[\\/]", name)[-1]
    name = _CONTROL_RE.sub("", name).strip().strip(".")
    if len(name) > MAX_FILENAME_CHARS:
        stem, dot, ext = name.rpartition(".")
        ext = ext[:16] if dot else ""
        name = (stem if dot else name)[: MAX_FILENAME_CHARS - len(ext) - 1].rstrip() + (
            f".{ext}" if ext else "")
    return name or "unnamed upload"


FORMAT_EXTENSIONS = {
    "PNG": (".png",),
    "JPEG": (".jpg", ".jpeg", ".jpe", ".jfif"),
    "BMP": (".bmp", ".dib"),
    "PPM": (".ppm", ".pgm", ".pbm", ".pnm"),
}
FORMAT_MIME = {"PNG": "image/png", "JPEG": "image/jpeg", "BMP": "image/bmp",
               "PPM": "image/x-portable-anymap"}


def describe_upload(raw_filename: str, content_type: str, contents: bytes, img) -> dict:
    """Facts about the uploaded bytes. Only these survive the request, never the bytes."""
    display = sanitize_filename(raw_filename)
    ext = os.path.splitext(display)[1].lower()
    fmt = (getattr(img, "format", None) or "").upper()
    expected = FORMAT_EXTENSIONS.get(fmt, ())
    return {
        "file_name": display,
        "file_name_was_sanitized": display != (raw_filename or ""),
        "size_bytes": len(contents),
        "sha256": hashlib.sha256(contents).hexdigest(),
        "detected_format": fmt or "unknown",
        "detected_mime_type": FORMAT_MIME.get(fmt),
        "declared_content_type": (content_type or "")[:100] or None,
        "extension": ext or None,
        "extension_matches_format": (ext in expected) if ext else None,
        "width": int(img.size[0]),
        "height": int(img.size[1]),
        "colour_mode": img.mode,
    }


# --- Redaction ------------------------------------------------------------------------------

_POSIX_ROOTS = ("home", "root", "usr", "opt", "var", "tmp", "etc", "srv", "mnt", "app",
                "workspace", "Users", "private", "Library", "data")
_ROOTS = "|".join(_POSIX_ROOTS)
_PATH_PATTERNS = [
    # Quoted paths may contain spaces: redact up to the closing quote.
    (re.compile(r"(['\"])(?:[A-Za-z]:[\\/]|\\\\|/(?:%s)/)[^'\"\r\n]*\1" % _ROOTS), r"\1<path>\1"),
    (re.compile(r"\\\\[^\s'\"<>|]+"), "<path>"),                      # UNC \\server\share
    (re.compile(r"\b[A-Za-z]:[\\/]\S*"), "<path>"),                   # C:\dir\file
    (re.compile(r"\S*\\\S*"), "<path>"),                               # leftover a\b fragments
    (re.compile(r"(?<![\w.:/<])/(?:%s)(?:/[^\s'\"<>|]+)+" % _ROOTS), "<path>"),
]


def redact_paths(value):
    """
    Return `value` with absolute filesystem paths replaced by "<path>", recursively.

    Detector errors are passed through to users (an excluded branch must say why), but an
    exception message can quote a server path. Relative API URLs such as /explain/x.png are
    left alone: only Windows drive/UNC paths and POSIX paths under common system roots match.
    """
    if isinstance(value, str):
        if value.startswith("data:"):
            return value  # embedded images: base64 is not a path and must stay intact
        out = value
        for root in {PROJECT_ROOT, PROJECT_ROOT.replace("\\", "/")}:
            out = out.replace(root, "<app>")
        for pattern, repl in _PATH_PATTERNS:
            out = pattern.sub(repl, out)
        return out
    if isinstance(value, dict):
        return {k: redact_paths(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_paths(v) for v in value]
    return value


# --- Retention ------------------------------------------------------------------------------

class ReportStore:
    """In-memory analysis records with a time-to-live and a size cap (oldest evicted)."""

    def __init__(self, ttl_seconds: int = RETENTION_SECONDS, max_entries: int = MAX_RECORDS,
                 clock=time.time):
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._clock = clock
        self._items = {}
        self._lock = threading.Lock()

    def _purge(self, now):
        for key in [k for k, (t, _, _) in self._items.items() if now - t > self.ttl_seconds]:
            del self._items[key]
        while len(self._items) > self.max_entries:
            del self._items[min(self._items, key=lambda k: self._items[k][0])]

    def put(self, analysis_id: str, record: dict, *, owner=None) -> float:
        """Store a record; returns its expiry time (epoch seconds)."""
        with self._lock:
            now = self._clock()
            self._items[analysis_id] = (now, record, owner)
            self._purge(now)
            return now + self.ttl_seconds

    def get(self, analysis_id: str, *, owner=None):
        with self._lock:
            self._purge(self._clock())
            item = self._items.get(analysis_id)
            return None if item is None or item[2] != owner else item[1]

    def forget(self, owner, scan=None):
        with self._lock:
            for key, (_, _, user) in list(self._items.items()):
                if user == owner and (scan is None or key == scan):
                    del self._items[key]

    def history(self, owner):
        with self._lock:
            self._purge(self._clock())
            return [{"id": key, "time": rec["analysed_at_utc"],
                     "verdict": rec["analysis"]["verdict"],
                     "format": rec["input"].get("detected_format"),
                     "filename": rec["input"].get("file_name"),
                     "expires": utc_now_iso(created + self.ttl_seconds)}
                    for key, (created, rec, user) in reversed(self._items.items())
                    if user == owner][:100]

    def purge(self):
        with self._lock:
            self._purge(self._clock())

    def __len__(self):
        with self._lock:
            self._purge(self._clock())
            return len(self._items)


def prune_expired_files(directory: str, max_age_seconds: int, now: float = None) -> int:
    """Delete generated `<analysis id>.png` files older than max_age_seconds. Returns count."""
    if not os.path.isdir(directory):
        return 0
    now = time.time() if now is None else now
    removed = 0
    for entry in os.scandir(directory):
        stem, ext = os.path.splitext(entry.name)
        # Only files this service names: req_<digits>[_<hex>].png. Anything else is left.
        if ext != ".png" or not re.fullmatch(r"req_[0-9]{13}(?:_[0-9a-f]{12})?", stem):
            continue
        try:
            if entry.is_file() and now - entry.stat().st_mtime > max_age_seconds:
                os.remove(entry.path)
                removed += 1
        except OSError:
            pass  # removed concurrently or locked; the next pass retries
    return removed


# --- Model provenance -----------------------------------------------------------------------

_PROVENANCE_CACHE = {}
_PROVENANCE_LOCK = threading.Lock()
_CHECKPOINT_FIELDS = ("arch", "in_channels", "img_size", "crop_mode", "epoch", "best_epoch",
                      "selection_metric", "best_val_auc", "best_val_acc",
                      "val_majority_baseline")


def _round(value, digits=4):
    if isinstance(value, (bool, int)) or not isinstance(value, float):
        return value
    return round(float(value), digits) if math.isfinite(float(value)) else None


def checkpoint_provenance(model_path: str) -> dict:
    """
    Name, SHA-256 and training metadata of a checkpoint, cached by size and mtime.

    Only the file name is reported, never its location. Values come from the checkpoint
    itself; a field the checkpoint does not record is left out rather than guessed.
    """
    resolved = model_path if os.path.isabs(model_path) else os.path.join(PROJECT_ROOT, model_path)
    info = {"file": os.path.basename(model_path)}
    try:
        st = os.stat(resolved)
    except OSError:
        return {**info, "present": False}
    key = (os.path.normcase(resolved), st.st_size, st.st_mtime_ns)
    with _PROVENANCE_LOCK:
        if key in _PROVENANCE_CACHE:
            return dict(_PROVENANCE_CACHE[key])

    info.update(present=True, size_bytes=st.st_size,
                modified_utc=utc_now_iso(st.st_mtime))
    digest = hashlib.sha256()
    with open(resolved, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    info["sha256"] = digest.hexdigest()
    try:
        from app.checkpoints import load_checkpoint  # local import: imports torch
        ckpt = load_checkpoint(resolved, map_location="cpu")
        if isinstance(ckpt, dict):
            for field in _CHECKPOINT_FIELDS:
                if field in ckpt:
                    info[field] = _round(ckpt[field])
            best = next((h for h in ckpt.get("history") or []
                         if isinstance(h, dict) and h.get("epoch") == ckpt.get("best_epoch")), None)
            if best:
                info["training_samples"] = best.get("train_samples")
                info["validation_samples"] = best.get("val_samples")
            config = ckpt.get("config")
            if isinstance(config, dict):
                info["training_config"] = {k: _round(v) for k, v in config.items()
                                           if isinstance(v, (str, int, float, bool))}
            runtime = ckpt.get("runtime")
            if isinstance(runtime, dict):
                info["training_runtime"] = {k: str(v) for k, v in runtime.items()}
    except Exception as e:  # metadata is optional; the hash above is still valid
        info["metadata_error"] = redact_paths(f"could not read checkpoint metadata: {e}")
    with _PROVENANCE_LOCK:
        _PROVENANCE_CACHE[key] = dict(info)
    return info


PROVENANCE_FILE_ENV = "STEGOSHIELD_PROVENANCE_FILE"
DEFAULT_PROVENANCE_FILE = "models/provenance.json"


def dataset_provenance() -> dict:
    """
    Operator-supplied dataset/model provenance, if configured.

    Read from the JSON object in $STEGOSHIELD_PROVENANCE_FILE or models/provenance.json.
    Only scalar values (and lists of scalars) are copied, with lengths capped. Nothing is
    filled in when the file is absent.
    """
    path = os.environ.get(PROVENANCE_FILE_ENV) or DEFAULT_PROVENANCE_FILE
    resolved = path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)
    if not os.path.isfile(resolved):
        return {"configured": False,
                "note": "No dataset provenance file is configured "
                        f"(set {PROVENANCE_FILE_ENV} or add {DEFAULT_PROVENANCE_FILE})."}
    try:
        if os.path.getsize(resolved) > 64 * 1024:
            raise ValueError("provenance file is larger than 64 KB")
        with open(resolved, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("provenance file must contain a JSON object")
    except Exception as e:
        return {"configured": True, "error": redact_paths(f"provenance file unreadable: {e}")}

    def clean(v):
        if isinstance(v, (bool, int, float)) or v is None:
            return v
        if isinstance(v, list):
            return [clean(x) for x in v[:20] if isinstance(x, (str, int, float, bool))]
        return redact_paths(str(v))[:500]

    fields = {str(k)[:80]: clean(v) for k, v in list(data.items())[:40]
              if not isinstance(v, dict)}
    return {"configured": True, "fields": fields}


def model_inventory(detector) -> list:
    """Every detector the service can run, with its version information."""
    from app.ensemble import fusion

    spatial = checkpoint_provenance(detector.spatial_model_path)
    jpeg = checkpoint_provenance(detector.jpeg_model_path)
    return [
        {"branch": "classical", "name": BRANCH_NAMES["classical"], "kind": "rule-based",
         "version": "fusion configuration of 2026-10-07 (hand-set thresholds)",
         "checkpoint": None},
        {"branch": "spatial_dl", "name": BRANCH_NAMES["spatial_dl"],
         "kind": "convolutional network", "checkpoint": spatial},
        {"branch": "jpeg_dl", "name": BRANCH_NAMES["jpeg_dl"],
         "kind": "convolutional network", "checkpoint": jpeg},
        {"branch": "payload_structure", "name": BRANCH_NAMES["payload_structure"],
         "kind": "rule-based (sequential LSB text test)",
         "version": f"evidence threshold {fusion.PAYLOAD_EVIDENCE_THRESHOLD}",
         "checkpoint": None},
    ] + ([{"branch": "jpeg_dctr", "name": "DCTR JPEG detector (decides only in-scope JPEGs under a JPEG rule; otherwise display-only)",
           "kind": "logistic regression on DCTR features",
           "checkpoint": dctr_model_provenance(detector.jpeg_dctr_model_path)}]
         if getattr(detector, "jpeg_dctr_model_path", None) else []) \
      + ([{"branch": "jpeg_cnn", "name": "JPEG CNN detector (EfficientNet; decides only in-scope JPEGs under a JPEG rule)",
           "kind": "convolutional network on decoded JPEG pixels",
           "checkpoint": cnn_model_provenance(detector.jpeg_cnn_model_path)}]
         if getattr(detector, "jpeg_cnn_model_path", None) else [])


def cnn_model_provenance(model_path: str) -> dict:
    """File name, SHA-256 and training facts of the EfficientNet JPEG detector."""
    resolved = model_path if os.path.isabs(model_path) else os.path.join(PROJECT_ROOT, model_path)
    info = {"file": os.path.basename(model_path)}
    if not os.path.isfile(resolved):
        return {**info, "present": False}
    try:
        from app.jpeg_dl.cnn_detector import load_model
        model = load_model(resolved)
        meta = model.meta
        info.update(present=True, sha256=model.sha256, arch=meta.get("arch", "efficientnet_b0"),
                    qualities=model.qualities, trained_utc=meta.get("trained_utc"),
                    dataset=meta.get("dataset"), test_summary=meta.get("test_summary"))
    except Exception as e:
        info.update(present=True, metadata_error=redact_paths(f"could not read the JPEG CNN model: {e}"))
    return info


def dctr_model_provenance(model_path: str) -> dict:
    """File name, SHA-256 and training facts of the DCTR model (an .npz, not a torch file)."""
    resolved = model_path if os.path.isabs(model_path) else os.path.join(PROJECT_ROOT, model_path)
    info = {"file": os.path.basename(model_path)}
    if not os.path.isfile(resolved):
        return {**info, "present": False}
    try:
        from app.jpeg_dl.dctr_detector import load_model
        model = load_model(resolved)
        meta = model.meta
        info.update(present=True, sha256=model.sha256, mode=meta.get("mode"), C=meta.get("C"),
                    threshold=_round(meta.get("threshold")), qualities=meta.get("qualities"),
                    embedding_methods=meta.get("embedding_methods"), trained_utc=meta.get("trained_utc"),
                    dataset=meta.get("dataset"), test_summary=meta.get("test_summary"))
    except Exception as e:
        info.update(present=True, metadata_error=redact_paths(f"could not read the DCTR model: {e}"))
    return info


# --- Assessment: per-detector rows, thresholds, limitations ----------------------------------

def _spatial_flag_threshold():
    from app.spatial_dl import predict_spatial_dl
    try:
        return inspect.signature(predict_spatial_dl).parameters["threshold"].default
    except (KeyError, ValueError, TypeError):
        return None


def detector_rows(result: dict) -> list:
    """One row per detector, built only from fields the analysis returned."""
    branches = result.get("branch_results") or {}
    components = {c.get("branch"): c for c in (result.get("fusion") or {}).get("components", [])}
    rows = []
    for branch in ("classical", "spatial_dl", "jpeg_dl", "payload_structure"):
        b = branches.get(branch)
        if b is None:
            rows.append({"branch": branch, "name": BRANCH_NAMES[branch], "status": "missing",
                         "reason": "the analysis returned no output for this detector",
                         "score": None})
            continue
        comp = components.get(branch, {})
        row = {"branch": branch, "name": BRANCH_NAMES[branch],
               "role": ("verdict override only (not fused)" if branch == "payload_structure"
                        else "fused"),
               "flagged": b.get("flagged")}
        if b.get("applicable") is False:
            row.update(status="not_applicable", score=None, reason=b.get("reason"))
        elif b.get("error"):
            row.update(status="failed", score=None, reason=b.get("error"))
        elif branch == "payload_structure":
            row.update(status="available" if b.get("available") else "unavailable",
                       score=b.get("evidence"), score_kind="text evidence E (log10 GLR)",
                       threshold=b.get("evidence_threshold"))
        else:
            included = bool(comp.get("included"))
            row.update(status="included" if included else "excluded",
                       weight=comp.get("weight") if included else 0.0,
                       contribution=comp.get("contribution") if included else 0.0,
                       reason=None if included else comp.get("reason"))
            if branch == "classical":
                row.update(score=comp.get("score"), score_kind="consensus vote (0 / 0.5 / 1)",
                           consensus_verdict=b.get("consensus_verdict"),
                           rs_payload_estimate_bpp=b.get("estimated_payload"),
                           rs_channel=b.get("channel"))
            else:
                # An untrained network's output is not a detection: show no score for it.
                trained = bool(b.get("weights_loaded"))
                row.update(score=b.get("score") if trained else None,
                           score_kind="uncalibrated softmax output",
                           model=b.get("model"), weights_loaded=trained)
                if branch == "spatial_dl":
                    row.update(tiles_scored=b.get("tiles_scored"),
                               aggregation=b.get("aggregation"))
        rows.append(row)
    return rows


RULE_TEXT = {
    "payload_override": "payload-structure rule (text evidence at or above its cut)",
    "score_band": "score band on the combined score",
    "abstain": "abstained: a condition below rules out a score-band result",
}


def decision_summary(result: dict) -> dict:
    """The decision policy's outcome for this analysis, as returned by the detector."""
    d = result.get("decision") or {}
    if not d:
        return {}
    out = dict(d)
    out["rule_text"] = RULE_TEXT.get(d.get("rule"), d.get("rule"))
    out["blocking_reasons"] = [r for r in d.get("reasons") or [] if r.get("blocking")]
    out["cautions"] = [r for r in d.get("reasons") or [] if not r.get("blocking")]
    return out


def _band_rule(t: dict, band_decides_stego: bool = True) -> str:
    stego, clean = t.get("stego_detected"), t.get("uncertain")
    parts = [(f"STEGO DETECTED if confidence >= {stego}" if band_decides_stego else
              f"UNCERTAIN (band_only_evidence) if confidence >= {stego}: the score alone never "
              "reports STEGO DETECTED; that needs the payload-structure rule")
             if stego is not None else "the band never returns STEGO DETECTED",
             f"NO STEGO DETECTED if confidence < {clean}" if clean is not None
             else "the band never returns NO STEGO DETECTED",
             "no uncertainty region (UNCERTAIN only from the abstention conditions)"
             if stego is not None and stego == clean else "otherwise UNCERTAIN"]
    return "; ".join(parts)


def _jpeg_rule_rows(result: dict) -> list:
    """The JPEG rule's row, when the policy has one (abstain-v4 / v5)."""
    d = result.get("decision") or {}
    rule = d.get("jpeg_rule") or {}
    if not rule.get("enabled"):
        return []
    t = d.get("thresholds") or {}
    cnn = rule.get("detector") == "cnn"
    lo, hi = t.get("clean_below"), t.get("stego_detected")
    cut = (f"score < {lo} -> NO STEGO DETECTED; " if lo is not None else "") + (
        f"score >= {hi} -> STEGO DETECTED" if rule.get("decides_stego") and hi is not None
        else "a higher score -> UNCERTAIN (never STEGO DETECTED)")
    if not rule.get("applied"):
        name = "JPEG rules"
    elif cnn:
        name = f"JPEG CNN rule (ALASKA2 colour JPEGs, quality {rule.get('quality')})"
    else:
        name = "DCTR JPEG rule (grayscale quality-75 512 px JPEGs only)"
    calibration = ("lines fitted per JPEG quality on ALASKA2 validation images (conformal, at most 1% of "
                   "clean images above the STEGO line, at most 10% of each method's stego below the "
                   "no-stego line) and checked on clean images from other sources; see docs/jpeg_cnn.md"
                   if cnn else
                   "thresholds fitted on ALASKA validation images (conformal, 1% clean "
                   "above the high line, <= 10% of each method's stego below the no-stego "
                   "line); see docs/jpeg_dctr.md")
    return [{"applies_to": name,
             "rule": cut if rule.get("applied") else
             "not applied to this image: " + "; ".join(rule.get("problems") or ["not a JPEG"]),
             "calibration": calibration}]


def thresholds(result: dict) -> list:
    """The decision thresholds that applied to this analysis, with calibration status."""
    fusion = result.get("fusion") or {}
    t = fusion.get("thresholds") or {}
    from app.ensemble import fusion as fusion_mod
    payload = (result.get("branch_results") or {}).get("payload_structure") or {}
    spatial_cut = _spatial_flag_threshold()
    source = t.get("source") or "legacy hand-set band (2026-10-07); not fitted or calibrated"
    validation = (result.get("decision") or {}).get("validation") or {}
    if source.startswith("legacy"):
        band_calibration = ("not calibrated: weights and thresholds were hand-set on "
                            "2026-10-07; confidence is a heuristic decision score, not a "
                            "probability")
    else:
        band_calibration = (source + ". Confidence itself is still a heuristic decision "
                            "score, not a probability.")
        far, miss = validation.get("clean_false_alarm_rate"), validation.get("stego_miss_rate")
        if far is not None and miss is not None:
            band_calibration += (
                f" Validation: {far:.2%} of clean images at or above the STEGO threshold, "
                f"{miss:.2%} of stego images below the clean threshold (class-conditional "
                "rates, not a per-image probability of error).")
    return [
        {"applies_to": "combined score (confidence)",
         "rule": _band_rule(t, (result.get("decision") or {}).get("band_decides_stego", True)),
         "calibration": band_calibration},
        {"applies_to": "decision policy (abstention)",
         "rule": ("UNCERTAIN, with a reason, when a required detector is unavailable, a score "
                  "is not finite, the input is outside the validated scope or the thresholds "
                  "were fitted for another model; the payload-structure rule still applies"),
         "calibration": ("rule-based; measured coverage and error rates are in "
                         "docs/decision_policy.md")},
        {"applies_to": "statistical analysis",
         "rule": (f"vote 1.0 if two detectors flag or per-channel RS >= "
                  f"{fusion_mod.CHANNEL_RS_STEGO} bpp; 0.5 for one corroborated flag; 0.0 "
                  f"when per-channel RS < {fusion_mod.CHANNEL_RS_CLEAN} bpp and chi-square "
                  "does not flag"),
         "calibration": "hand-set rule thresholds; the vote is not a probability"},
        {"applies_to": "spatial deep model",
         "rule": (f"branch flag when score > {spatial_cut}; the fusion uses the raw score"
                  if spatial_cut is not None else "the fusion uses the raw score"),
         "calibration": ("uncalibrated softmax output (max over tiles); no calibrated "
                         "operating threshold is applied in the API")},
        {"applies_to": "JPEG deep model",
         "rule": "used only for JPEG input with a trained checkpoint",
         "calibration": "no trained JPEG checkpoint has been validated"},
    ] + _jpeg_rule_rows(result) + [
        {"applies_to": "payload structure",
         "rule": (f"evidence E >= {payload.get('evidence_threshold', fusion_mod.PAYLOAD_EVIDENCE_THRESHOLD)}"
                  " raises the verdict to STEGO DETECTED; never lowers it"),
         "calibration": ("detector default cut chosen on validation data; its false-alarm "
                         "rate on ordinary photographs has not been measured")},
    ]


BASE_LIMITATIONS = [
    "Validated only for RGB PNG images carrying script payloads (js, html_js, powershell, "
    "ethereum, url_ip) embedded by sequential LSB replacement, as in this project's dataset. "
    "Other embedding methods, JPEG steganography and camera photographs are not validated.",
    "The combined score is a heuristic decision score built from detectors on different "
    "scales. It is not a probability that the image contains hidden data.",
    "NO STEGO DETECTED means the available detectors did not reach their thresholds. It "
    "does not prove that the image contains no hidden data.",
    "The spatial model was trained on top-left 256-pixel crops. Measured weaknesses include "
    "missed payloads that do not start at the image origin and false alarms after "
    "upscaling. Nearest-neighbour and bilinear x2 upscaled images are detected and answered "
    "UNCERTAIN; bicubic or Lanczos upscaling is not detected.",
    "The payload-structure check assumes " + "{assumption}" + ".",
    "UNCERTAIN means the decision policy abstained for the reason stated. It is not a "
    "probability of error, and any validation rates shown were measured on held-out "
    "validation images from this project's dataset only.",
    "Grad-CAM shows which regions raised the spatial model's score. It is not a map of where "
    "hidden data is stored.",
    "Detection indicates the statistical presence of hidden data only. It does not analyse, "
    "extract or confirm execution of any payload.",
]


def limitations(result: dict) -> list:
    from app.ensemble import fusion as fusion_mod
    items = [s.replace("{assumption}", fusion_mod.PAYLOAD_ASSUMPTION) for s in BASE_LIMITATIONS]
    branches = result.get("branch_results") or {}
    rule = (result.get("decision") or {}).get("jpeg_rule") or {}
    outcomes = "NO STEGO DETECTED or UNCERTAIN" + ("" if rule.get("decides_stego") is False else " or STEGO DETECTED")
    if rule.get("applied") and rule.get("detector") == "cnn":
        items.insert(0, f"This image is a colour quality-{rule.get('quality')} JPEG. Its result comes from "
                        "the JPEG CNN detector alone, validated on ALASKA2 images with JMiPOD, "
                        f"J-UNIWARD and UERD and checked on clean images from other sources. It can report "
                        f"{outcomes}. Hidden data made with other tools, smaller payloads or images "
                        "re-saved by other software was not measured.")
    elif rule.get("applied"):
        items.insert(0, "This image is a grayscale quality-75 JPEG. Its result comes from the "
                        "DCTR JPEG detector alone, validated only on ALASKA images with "
                        "J-UNIWARD, UERD and nsF5 at 0.4 bpnzAC. It can report " + outcomes +
                        "; on ALASKA test images about "
                        "6.5% of stego images (10.4% for J-UNIWARD) scored below its no-stego line.")
    elif (branches.get("jpeg_dl") or {}).get("applicable"):
        items.insert(0, "This image is a JPEG outside the validated scope: the verdict rules "
                        "cover PNG/BMP pixels, and the JPEG detectors decide only the JPEG formats "
                        "their rules validated" + (" when the policy enables them"
                        if not rule.get("enabled") else "") + ".")
    if result.get("degraded"):
        excluded = [r["name"] for r in detector_rows(result)
                    if r.get("status") in ("excluded", "failed", "unavailable", "missing")]
        items.insert(0, "Degraded analysis: " + (", ".join(excluded) or "one or more detectors")
                        + " did not contribute.")
    return items


def build_assessment(result: dict) -> dict:
    """Additive summary for the API response and dashboard: label, rows, thresholds, limits."""
    verdict = result.get("verdict")
    return {
        "verdict_label": VERDICT_LABELS.get(verdict, str(verdict)),
        "score_kind": "heuristic decision score (not a probability)",
        "decision": decision_summary(result),
        "detectors": detector_rows(result),
        "thresholds": thresholds(result),
        "limitations": limitations(result),
        "not_proof": NOT_PROOF_STATEMENT,
    }


# --- Report ---------------------------------------------------------------------------------

DATA_PNG_RE = re.compile(r"^data:image/png;base64,[A-Za-z0-9+/=]+$")


def build_report(record: dict) -> dict:
    """Assemble the report document from a stored analysis record."""
    result = record["analysis"]
    explanation = result.get("explanation") or {}
    branches = result.get("branch_results") or {}
    rows = detector_rows(result)
    failures = [{"branch": r["branch"], "name": r["name"], "status": r["status"],
                 "reason": r.get("reason")}
                for r in rows if r.get("status") in ("failed", "excluded", "unavailable", "missing")]
    gradcam = explanation.get("gradcam_b64") or ""
    fusion = result.get("fusion") or {}
    return {
        "report_type": f"{APP_NAME} — automated image analysis report",
        "schema_version": REPORT_SCHEMA_VERSION,
        "analysis_id": record["analysis_id"],
        "analysed_at_utc": record["analysed_at_utc"],
        "report_generated_at_utc": utc_now_iso(),
        "service": {"name": APP_NAME, "api_version": API_VERSION},
        "input": record["input"],
        "result": {
            "verdict": result.get("verdict"),
            "verdict_label": VERDICT_LABELS.get(result.get("verdict"), result.get("verdict")),
            "confidence": result.get("confidence"),
            "confidence_kind": "heuristic decision score (not a probability)",
            "fusion_band_verdict": fusion.get("verdict"),
            "verdict_override": result.get("verdict_override"),
            "degraded": result.get("degraded"),
            "abstained": (result.get("decision") or {}).get("abstained"),
            "uncertainty_reasons": (result.get("decision") or {}).get("uncertainty_reasons"),
        },
        "decision": result.get("decision"),
        "detectors": rows,
        "detector_outputs": branches,
        "fusion": {k: fusion.get(k) for k in ("method", "formula", "base_weights", "thresholds",
                                              "components", "note")},
        "fusion_weights": result.get("fusion_weights"),
        "thresholds": thresholds(result),
        "models": record.get("models"),
        "dataset_provenance": record.get("dataset_provenance"),
        "timing": {"detector_latency_ms": result.get("latency_ms"),
                   "total_duration_ms": record.get("duration_ms")},
        "failures": failures,
        "warnings": result.get("warnings", []),
        "explainability": {
            "method": explanation.get("method"),
            "status": explanation.get("status"),
            "target_layer": explanation.get("target_layer"),
            "explained_tile": explanation.get("tile_original"),
            "explained_score": explanation.get("explained_score"),
            "score_consistent": explanation.get("score_consistent"),
            "caveat": explanation.get("caveat"),
            "gradcam_png": gradcam if DATA_PNG_RE.match(gradcam) else None,
        },
        # No payload text is included anywhere in the report (antivirus software detects the
        # recovered strings): only type, capabilities, ATT&CK IDs, defanged indicators, hash.
        "threat_analysis": result.get("threat_analysis"),
        "limitations": limitations(result),
        "retention": record.get("retention"),
        "disclaimer": result.get("disclaimer"),
        "not_proof": NOT_PROOF_STATEMENT,
    }


def _threat_html(threat) -> str:
    """Report section for the static payload analysis (no payload text, ever)."""
    if not threat:
        return "<p class='muted'>Not performed.</p>"
    if threat.get("error"):
        return f"<p>Payload analysis failed: {_e(threat['error'])}</p>"
    if not threat.get("payload_found"):
        reason = threat.get("reason") or "no framed payload was recovered"
        note = threat.get("note") or ""
        return f"<p>No hidden payload was recovered ({_e(reason)}). {_e(note)}</p>"
    ex = threat.get("extraction") or {}
    layout = ex.get("layout") or {}
    rows = [
        ("Content type", _e(threat.get("content_type"))),
        ("Triage level", f"{_e(threat.get('risk_level'))} — {_e(threat.get('risk_basis'))}"),
        ("Payload SHA-256", f"<code>{_e(ex.get('sha256'))}</code>"),
        ("Declared length", f"{_e(ex.get('declared_length'))} bytes; spans {_e(ex.get('pixels_spanned'))} pixels (rows 0–{_e(ex.get('last_row'))})"),
        ("Layout", _e(", ".join(f"{k}: {v}" for k, v in layout.items()))),
        ("Decoding layers", _e(", ".join(threat.get("decoding_layers") or []) or "none")),
        ("Evidence", _e("; ".join(threat.get("evidence") or []))),
    ]
    caps = threat.get("capabilities") or []
    cap_html = ("<ul>" + "".join(f"<li>{_e(c['id'])} ({_e(c['attack_id'])}): {_e(c['description'])}</li>"
                                 for c in caps) + "</ul>") if caps else "<p>No capability rule matched.</p>"
    techs = threat.get("attack_techniques") or []
    tech_html = "<ul>" + "".join(f"<li>{_e(t['id'])} {_e(t['name'])} — {_e(t['basis'])}</li>"
                                 for t in techs) + "</ul>"
    ind = threat.get("indicators") or {}
    ind_rows = [(k, _e(", ".join(ind.get(k) or []) or "—"))
                for k in ("urls", "domains", "ipv4", "crypto_addresses")]
    return (_kv_table(rows) + "<h3>Capabilities</h3>" + cap_html
            + "<h3>MITRE ATT&amp;CK techniques</h3>" + tech_html
            + "<h3>Indicators (defanged, not verified)</h3>" + _kv_table(ind_rows)
            + "<p class='muted'>The payload text itself is deliberately not included in this "
              "report. It was analysed in memory only and never executed.</p>")


def report_filename(analysis_id: str, fmt: str) -> str:
    """Server-chosen download name; the client's file name never reaches it."""
    if not ANALYSIS_ID_RE.match(analysis_id) or fmt not in ("html", "json", "pdf"):
        raise ValueError("invalid analysis id or report format")
    return f"stegoshield-report-{analysis_id}.{fmt}"


def render_json(report: dict) -> str:
    return json.dumps(report, indent=2, ensure_ascii=False)


def _e(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".") if math.isfinite(value) else "—"
    return html.escape(str(value), quote=True)


def _kv_table(pairs) -> str:
    rows = "".join(f"<tr><th scope='row'>{_e(k)}</th><td>{v}</td></tr>" for k, v in pairs)
    return f"<table class='kv'>{rows}</table>"


REPORT_CSS = """
:root{--ink:#20392f;--muted:#5f6d66;--line:#d9e0d6;--paper:#ffffff;--soft:#f4f6f1;
--red:#a83c35;--amber:#8a5c1e;--green:#275c45}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);
font:14px/1.55 Inter,"Segoe UI",Arial,sans-serif}main{max-width:900px;margin:0 auto;padding:32px 20px 48px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:15px;margin:28px 0 8px;padding-bottom:6px;
border-bottom:1px solid var(--line)}h3{font-size:13px;margin:16px 0 6px}p{margin:6px 0}.muted{color:var(--muted);font-size:12px}
.verdict{margin:18px 0;padding:16px 18px;border:1px solid var(--line);border-left:5px solid var(--green);
background:var(--soft);border-radius:6px}.verdict strong{font-size:20px;letter-spacing:.5px}
.verdict.stego{border-left-color:var(--red)}.verdict.uncertain{border-left-color:var(--amber)}
.proof{padding:12px 14px;border:1px solid #eddfc0;background:#fbf5e9;color:#6d4f22;border-radius:6px}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin:6px 0}th,td{text-align:left;
vertical-align:top;padding:6px 8px;border-bottom:1px solid var(--line);overflow-wrap:anywhere}
table.kv th{width:34%;color:var(--muted);font-weight:600}thead th{background:var(--soft)}
code,.mono{font-family:Consolas,"SFMono-Regular",monospace;font-size:12px;overflow-wrap:anywhere}
figure{margin:8px 0}figure img{max-width:256px;width:100%;image-rendering:pixelated;border:1px solid var(--line)}
ul{padding-left:20px}li{margin:3px 0}.table-wrap{overflow-x:auto}
.det th,.det td:nth-child(3),.det td:nth-child(4){white-space:nowrap}
@media print{main{padding:0}h2{break-after:avoid}table,figure{break-inside:avoid}}
"""


def render_html(report: dict) -> str:
    """Self-contained, printable HTML. Every dynamic value is escaped; no scripts."""
    inp = report.get("input") or {}
    res = report.get("result") or {}
    verdict = res.get("verdict")
    style = {"STEGO_DETECTED": "stego", "UNCERTAIN": "uncertain"}.get(verdict, "")
    blocking = [r for r in (report.get("decision") or {}).get("reasons") or [] if r.get("blocking")]
    why_uncertain = ("<p><strong>Why uncertain:</strong></p><ul>" + "".join(
        f"<li>{_e(r.get('title'))}: {_e(r.get('message'))}</li>" for r in blocking) + "</ul>"
        if verdict == "UNCERTAIN" and blocking else "")
    override = res.get("verdict_override") or {}
    timing = report.get("timing") or {}

    summary = _kv_table([
        ("Analysis ID", f"<code>{_e(report.get('analysis_id'))}</code>"),
        ("Analysed at (UTC)", _e(report.get("analysed_at_utc"))),
        ("Report generated at (UTC)", _e(report.get("report_generated_at_utc"))),
        ("Service", f"{_e((report.get('service') or {}).get('name'))} API "
                    f"{_e((report.get('service') or {}).get('api_version'))}"),
        ("Analysis duration", f"{_e(timing.get('total_duration_ms'))} ms total, "
                              f"{_e(timing.get('detector_latency_ms'))} ms in detectors"),
    ])
    input_table = _kv_table([
        ("File name (as supplied, sanitised)", _e(inp.get("file_name"))),
        ("SHA-256 of uploaded bytes", f"<code>{_e(inp.get('sha256'))}</code>"),
        ("Size", f"{_e(inp.get('size_bytes'))} bytes"),
        ("Dimensions", f"{_e(inp.get('width'))} × {_e(inp.get('height'))} px"),
        ("Detected format", f"{_e(inp.get('detected_format'))} ({_e(inp.get('detected_mime_type'))})"),
        ("Colour mode", _e(inp.get("colour_mode"))),
        ("Declared content type", _e(inp.get("declared_content_type"))),
        ("Extension matches detected format", _e(inp.get("extension_matches_format"))),
    ])

    det_rows = []
    for r in report.get("detectors") or []:
        extra = []
        if r.get("weight") is not None and r.get("status") == "included":
            extra.append(f"weight {_e(r.get('weight'))} → contributes {_e(r.get('contribution'))}")
        if r.get("threshold") is not None:
            extra.append(f"threshold {_e(r.get('threshold'))}")
        if r.get("consensus_verdict"):
            extra.append(f"consensus {_e(r.get('consensus_verdict'))}; RS estimate "
                         f"{_e(r.get('rs_payload_estimate_bpp'))} bpp ({_e(r.get('rs_channel'))})")
        if r.get("model"):
            extra.append(f"model {_e(r.get('model'))}")
        if r.get("tiles_scored") is not None:
            extra.append(f"{_e(r.get('tiles_scored'))} tiles, {_e(r.get('aggregation'))}")
        if r.get("reason"):
            extra.append(f"reason: {_e(r.get('reason'))}")
        det_rows.append(
            f"<tr><td>{_e(r.get('name'))}</td><td>{_e(r.get('role'))}</td>"
            f"<td>{_e(str(r.get('status') or '').replace('_', ' '))}</td>"
            f"<td class='mono'>{_e(r.get('score'))}</td>"
            f"<td>{_e(r.get('score_kind'))}</td><td>{_e(r.get('flagged'))}</td>"
            f"<td>{'; '.join(extra) or '—'}</td></tr>")
    detectors = ("<div class='table-wrap'><table class='det'><thead><tr><th>Detector</th><th>Role</th>"
                 "<th>Status</th><th>Score</th><th>Score type</th><th>Flagged</th>"
                 "<th>Details</th></tr></thead><tbody>" + "".join(det_rows) + "</tbody></table></div>")

    fusion = report.get("fusion") or {}
    fusion_table = _kv_table([
        ("Method", _e(fusion.get("method"))),
        ("Formula", f"<code>{_e(fusion.get('formula'))}</code>"),
        ("Base weights", _e(json.dumps(fusion.get("base_weights")))),
        ("Weights used (renormalised)", _e(json.dumps(report.get("fusion_weights")))),
        ("Combined score", f"{_e(res.get('confidence'))} ({_e(res.get('confidence_kind'))})"),
        ("Band verdict from combined score (before the payload rule and abstention)",
         _e(res.get("fusion_band_verdict"))),
        ("Verdict override applied", _e(override.get("applied"))),
        ("Override rule", _e(override.get("rule"))),
        ("Override reason", _e(override.get("reason"))),
        ("Note", _e(fusion.get("note"))),
    ])

    decision = decision_summary({"decision": report.get("decision")})
    dthr = decision.get("thresholds") or {}
    dval = decision.get("validation") or {}
    legacy = decision.get("legacy") or {}
    payload_rule = decision.get("payload_override") or {}

    def label(v):
        return _e(VERDICT_LABELS.get(v, v))

    decision_table = _kv_table([
        ("Policy", _e(decision.get("policy"))),
        ("Outcome", label(decision.get("verdict"))),
        ("Decided by", _e(decision.get("rule_text"))),
        ("Abstained (UNCERTAIN)", _e(decision.get("abstained"))),
        ("Band result of the combined score", label(decision.get("band_verdict"))),
        ("STEGO DETECTED at or above", _e(dthr.get("stego_detected"))),
        ("Score alone can report STEGO DETECTED",
         _e(decision.get("band_decides_stego", True))
         + ("" if decision.get("band_decides_stego", True) else
            " (no: a high score without payload evidence is UNCERTAIN)")),
        ("NO STEGO DETECTED below", _e(dthr.get("clean_below"))),
        ("Threshold source", _e(dthr.get("source"))),
        ("Payload-structure rule", f"enabled {_e(payload_rule.get('enabled'))}; evidence "
                                   f"{_e(payload_rule.get('evidence'))} vs cut "
                                   f"{_e(payload_rule.get('threshold'))}; fired "
                                   f"{_e(payload_rule.get('fired'))}"),
        ("Pre-policy (legacy) result",
         label(legacy.get("verdict")) + (" (differs)" if legacy.get("differs") else "")),
    ]) if decision else "<p class='muted'>No decision-policy record for this analysis.</p>"
    reason_rows = "".join(
        f"<tr><td>{_e(r.get('title'))}<br><code>{_e(r.get('code'))}</code></td>"
        f"<td>{'decided the outcome' if r.get('blocking') else 'caution only'}</td>"
        f"<td>{_e(r.get('message'))}</td></tr>" for r in decision.get("reasons") or [])
    reasons_html = ("<div class='table-wrap'><table><thead><tr><th>Reason</th><th>Effect</th>"
                    "<th>Detail</th></tr></thead><tbody>" + reason_rows + "</tbody></table></div>"
                    if reason_rows else "<p>No uncertainty reasons were raised.</p>")
    if dval:
        val_html = (_kv_table([(k.replace("_", " "), _e(v)) for k, v in dval.items()
                               if not isinstance(v, (dict, list))])
                    + "<p class='muted'>Measured on validation images when the thresholds were "
                      "fitted. These are class-conditional rates on this project's dataset, not "
                      "the probability that this result is wrong.</p>")
    else:
        val_html = ("<p class='muted'>The thresholds in force were not fitted on validation "
                    "data, so no validated error rates are available.</p>")

    thr = "".join(f"<tr><td>{_e(t.get('applies_to'))}</td><td>{_e(t.get('rule'))}</td>"
                  f"<td>{_e(t.get('calibration'))}</td></tr>" for t in report.get("thresholds") or [])
    thr_table = ("<div class='table-wrap'><table><thead><tr><th>Applies to</th><th>Rule</th>"
                 "<th>Calibration status</th></tr></thead><tbody>" + thr + "</tbody></table></div>")

    model_rows = []
    for m in report.get("models") or []:
        ck = m.get("checkpoint")
        if ck is None:
            version = _e(m.get("version"))
        elif not ck.get("present"):
            version = f"no checkpoint ({_e(ck.get('file'))} not present)"
        else:
            bits = [f"file {_e(ck.get('file'))}", f"SHA-256 <code>{_e(ck.get('sha256'))}</code>"]
            for label, key in (("architecture", "arch"), ("epoch", "epoch"),
                               ("best epoch", "best_epoch"), ("selection metric", "selection_metric"),
                               ("best validation AUC", "best_val_auc"), ("input size", "img_size"),
                               ("crop mode", "crop_mode"), ("training samples", "training_samples"),
                               ("validation samples", "validation_samples")):
                if ck.get(key) is not None:
                    bits.append(f"{label} {_e(ck.get(key))}")
            if ck.get("metadata_error"):
                bits.append(_e(ck.get("metadata_error")))
            version = "; ".join(bits)
        model_rows.append(f"<tr><td>{_e(m.get('name'))}</td><td>{_e(m.get('kind'))}</td>"
                          f"<td>{version}</td></tr>")
    models_table = ("<div class='table-wrap'><table><thead><tr><th>Detector</th><th>Kind</th>"
                    "<th>Version / provenance</th></tr></thead><tbody>" + "".join(model_rows)
                    + "</tbody></table></div>")

    prov = report.get("dataset_provenance") or {}
    if prov.get("fields"):
        prov_html = _kv_table([(k, _e(v)) for k, v in prov["fields"].items()])
    else:
        prov_html = f"<p class='muted'>{_e(prov.get('error') or prov.get('note') or 'Not configured.')}</p>"

    failures = report.get("failures") or []
    fail_html = ("<ul>" + "".join(f"<li>{_e(f.get('name'))}: {_e(f.get('status'))} — "
                                  f"{_e(f.get('reason'))}</li>" for f in failures) + "</ul>"
                 if failures else "<p>No detector failures or exclusions.</p>")
    warn = report.get("warnings") or []
    warn_html = ("<ul>" + "".join(f"<li>{_e(w)}</li>" for w in warn) + "</ul>") if warn else ""

    ex = report.get("explainability") or {}
    if ex.get("gradcam_png"):
        tile = ex.get("explained_tile") or {}
        ex_html = (f"<figure><img src='{_e(ex['gradcam_png'])}' alt='Grad-CAM overlay of the "
                   f"explained tile'><figcaption class='muted'>Tile "
                   f"{_e(tile.get('width'))} × {_e(tile.get('height'))} px at left "
                   f"{_e(tile.get('left'))}, top {_e(tile.get('top'))}; target layer "
                   f"{_e(ex.get('target_layer'))}; map status {_e(ex.get('status'))}; "
                   f"explained score {_e(ex.get('explained_score'))}"
                   f" (consistent with reported score: {_e(ex.get('score_consistent'))}).</figcaption>"
                   f"</figure><p class='muted'>{_e(ex.get('caveat'))}</p>")
    else:
        ex_html = (f"<p>No Grad-CAM image is available for this analysis (status: "
                   f"{_e(ex.get('status'))}).</p>")

    limits = "".join(f"<li>{_e(x)}</li>" for x in report.get("limitations") or [])
    ret = report.get("retention") or {}

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{_e(APP_NAME)} — analysis report {_e(report.get('analysis_id'))}</title>
<style>{REPORT_CSS}</style></head>
<body><main>
<h1>{_e(APP_NAME)} — automated image analysis report</h1>
<p class="muted">Report schema {_e(report.get('schema_version'))}. Print this page or save it as PDF from the browser to archive it.</p>
<div class="verdict {style}"><span class="muted">Outcome</span><br><strong>{_e(res.get('verdict_label'))}</strong>
<p>Combined score {_e(res.get('confidence'))} — {_e(res.get('confidence_kind'))}.{' Degraded analysis: not every detector contributed.' if res.get('degraded') else ''}</p>{why_uncertain}</div>
<p class="proof"><strong>Important.</strong> {_e(report.get('not_proof'))}</p>
<h2>Analysis</h2>{summary}
<h2>Uploaded file</h2>{input_table}
<h2>Detector results</h2>{detectors}
<h2>Hidden payload analysis (static, never executed)</h2>{_threat_html(report.get('threat_analysis'))}
<h2>Decision policy and uncertainty</h2>{decision_table}
<h3>Uncertainty reasons</h3>{reasons_html}
<h3>Validated error rates of the thresholds</h3>{val_html}
<h2>Ensemble fusion</h2>{fusion_table}
<h2>Thresholds and calibration</h2>{thr_table}
<h2>Models and versions</h2>{models_table}
<h2>Dataset and model provenance</h2>{prov_html}
<h2>Detector failures and notes</h2>{fail_html}{warn_html}
<h2>Explainability</h2>{ex_html}
<h2>Limitations</h2><ul>{limits}</ul>
<h2>Retention</h2><p class="muted">{_e(ret.get('policy'))}</p>
<p class="muted">{_e(report.get('disclaimer'))}</p>
</main></body></html>
"""


def retention_policy_text() -> str:
    minutes = RETENTION_SECONDS // 60
    return (f"Uploaded image bytes are not stored. The analysis record behind this report is "
            f"kept in server memory for {minutes} minutes (at most {MAX_RECORDS} records) and "
            f"is lost on restart; Grad-CAM images are deleted after {minutes} minutes.")
