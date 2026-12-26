"""
Analysis reports, upload validation and retention (app/reports.py, app/main.py).

Covers the report workflow end to end: a normal upload produces an analysis ID, the SHA-256
of the exact bytes and downloadable HTML/JSON reports; invalid uploads are refused; missing
or failing detectors are reported as such (never with an invented score); report names and
detector errors cannot leak server paths; records and Grad-CAM files expire.
"""

import hashlib
import io
import json
import os
import re
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import app.main as main
from app import reports
from app.ensemble import fusion
from tests.test_payload_structure_override import _classical, _fake_spatial

client = TestClient(main.app)
PROJECT_ROOT = reports.PROJECT_ROOT
ID_RE = re.compile(r"^req_[0-9]{13}_[0-9a-f]{12}$")


def png_bytes(size=(64, 64), seed=0, mode="RGB"):
    rng = np.random.default_rng(seed)
    channels = {"RGB": 3, "RGBA": 4}[mode]
    img = Image.fromarray(rng.integers(0, 256, size=(*size, channels), dtype=np.uint8), mode)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def upload(path="/analyze", data=None, name="sample.png", ctype="image/png", **kw):
    data = png_bytes() if data is None else data
    return client.post(path, files={"file": (name, data, ctype)}, **kw)


@pytest.fixture
def fixed_branches(monkeypatch, tmp_path):
    """Known branch outputs with no model inference, so failures can be injected."""
    def apply(spatial=_fake_spatial(0.2), classical=_classical("CLEAN"), rs_error=None):
        monkeypatch.setattr(fusion, "predict_spatial_dl", spatial)
        monkeypatch.setattr(fusion, "analyze_classical", classical)

        def rs(plane):
            if rs_error:
                raise rs_error
            return {"method": "rs_analysis", "estimated_payload": 0.0, "flagged": False}
        monkeypatch.setattr(fusion, "analyze_rs", rs)
        monkeypatch.setattr(fusion, "load_spatial_model", lambda *a, **k: (None, None, False))
        monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    return apply


def assert_no_server_paths(text):
    for root in {PROJECT_ROOT, PROJECT_ROOT.replace("\\", "/")}:
        assert root not in text
    assert not re.search(r"\b[A-Za-z]:\\", text), "a Windows drive path leaked"


# --- Normal upload and report generation -----------------------------------------------------

def test_analyze_records_upload_facts_and_report_links():
    data = png_bytes((96, 80), seed=1)
    res = upload(data=data, name="holiday photo.png")
    assert res.status_code == 200
    body = res.json()

    assert ID_RE.match(body["analysis_id"]) and body["request_id"] == body["analysis_id"]
    inp = body["input"]
    assert inp["sha256"] == hashlib.sha256(data).hexdigest()
    assert inp["size_bytes"] == len(data)
    assert (inp["width"], inp["height"], inp["detected_format"]) == (80, 96, "PNG")
    assert inp["file_name"] == "holiday photo.png" and inp["extension_matches_format"] is True
    assert body["report"]["html_url"] == f"/reports/{body['analysis_id']}.html"
    assert body["report"]["json_url"] == f"/reports/{body['analysis_id']}.json"

    a = body["assessment"]
    assert a["verdict_label"] in ("STEGO DETECTED", "NO STEGO DETECTED", "UNCERTAIN")
    assert "not a probability" in a["score_kind"]
    assert [d["branch"] for d in a["detectors"]] == ["classical", "spatial_dl", "jpeg_dl",
                                                     "payload_structure"]
    assert "not conclusive forensic proof" in a["not_proof"].lower()
    # Existing contract fields are untouched.
    for key in ("verdict", "confidence", "degraded", "branch_results", "fusion", "explanation",
                "latency_ms", "disclaimer", "verdict_override"):
        assert key in body


def test_analysis_ids_are_unique():
    ids = {upload(data=png_bytes((16, 16), seed=i)).json()["analysis_id"] for i in range(3)}
    assert len(ids) == 3


def test_html_report_download():
    data = png_bytes(seed=2)
    body = upload(data=data, name="evidence.png").json()
    res = client.get(body["report"]["html_url"])

    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    assert res.headers["content-disposition"] == (
        f'attachment; filename="stegoshield-report-{body["analysis_id"]}.html"')
    assert res.headers["cache-control"] == "no-store"
    assert res.headers["x-content-type-options"] == "nosniff"
    assert "default-src 'none'" in res.headers["content-security-policy"]

    html = res.text
    assert body["analysis_id"] in html
    assert hashlib.sha256(data).hexdigest() in html
    assert body["assessment"]["verdict_label"] in html
    assert "not conclusive forensic proof" in html.lower()
    assert "evidence.png" in html and body["analysed_at_utc"] in html
    assert "0.55" in html and "0.35" in html  # fusion thresholds
    assert "Payload structure" in html
    assert "<script" not in html.lower()
    assert_no_server_paths(html)
    ckpt = next(m for m in body_models(body) if m["branch"] == "spatial_dl")["checkpoint"]
    if ckpt.get("present"):
        assert ckpt["sha256"] in html


def body_models(body):
    return client.get(body["report"]["json_url"]).json()["models"]


def test_json_report_contents():
    data = png_bytes(seed=3)
    body = upload(data=data).json()
    res = client.get(body["report"]["json_url"])
    assert res.status_code == 200
    assert res.headers["content-disposition"].endswith(f'stegoshield-report-{body["analysis_id"]}.json"')
    report = res.json()

    assert report["analysis_id"] == body["analysis_id"]
    assert report["input"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert report["result"]["verdict"] == body["verdict"]
    assert report["result"]["confidence"] == body["confidence"]
    assert report["result"]["confidence_kind"].endswith("(not a probability)")
    assert report["result"]["verdict_override"] == body["verdict_override"]
    assert report["detector_outputs"]["payload_structure"] == body["branch_results"]["payload_structure"]
    assert {k: report["fusion"]["thresholds"][k] for k in ("stego_detected", "uncertain")} ==         {"stego_detected": 0.55, "uncertain": 0.35}
    assert report["decision"] == body["decision"]
    assert {t["applies_to"] for t in report["thresholds"]} >= {"combined score (confidence)",
                                                               "payload structure"}
    assert all(t["calibration"] for t in report["thresholds"])
    # The display-only DCTR JPEG detector is listed last when it is configured.
    assert [m["branch"] for m in report["models"]] == ["classical", "spatial_dl", "jpeg_dl",
                                                       "payload_structure", "jpeg_dctr", "jpeg_cnn"]
    spatial = report["models"][1]["checkpoint"]
    assert spatial["file"] == "spatial_srnet.pt"
    if spatial["present"]:
        assert re.fullmatch(r"[0-9a-f]{64}", spatial["sha256"])
    assert report["models"][2]["checkpoint"]["present"] is os.path.isfile(
        os.path.join(PROJECT_ROOT, "models", "jpeg_dl.pt"))
    assert report["timing"]["total_duration_ms"] >= report["timing"]["detector_latency_ms"] >= 0
    assert report["limitations"] and "not conclusive forensic proof" in report["not_proof"].lower()
    assert "retention" in report and "not stored" in report["retention"]["policy"]
    assert_no_server_paths(json.dumps(report))


def test_post_report_is_stateless_download():
    before = len(main.report_store)
    res = upload("/report?format=json", data=png_bytes(seed=4))
    assert res.status_code == 200
    assert re.fullmatch(r'attachment; filename="stegoshield-report-req_[0-9]{13}_[0-9a-f]{12}\.json"',
                        res.headers["content-disposition"])
    assert res.json()["schema_version"] == reports.REPORT_SCHEMA_VERSION
    assert len(main.report_store) == before

    html = upload("/report", data=png_bytes(seed=4))
    assert html.status_code == 200 and html.headers["content-type"].startswith("text/html")
    assert upload("/report?format=xml").status_code == 422


def test_report_name_never_uses_client_filename():
    res = upload(name='..\\..\\windows/evil<b>&x.png')
    body = res.json()
    assert body["input"]["file_name"] == "evil<b>&x.png"
    assert body["input"]["file_name_was_sanitized"] is True
    report = client.get(body["report"]["html_url"])
    assert "evil" not in report.headers["content-disposition"]
    assert "evil&lt;b&gt;&amp;x.png" in report.text and "evil<b>" not in report.text


# --- Report lookup: traversal, malformed and expired names -----------------------------------

@pytest.mark.parametrize("name", [
    "..%2F..%2Fapp%2Fmain.py",
    "..%5C..%5Capp%5Cmain.py",
    "req_1.html",
    "req_1234567890123_ABCDEFABCDEF.html",
    "req_1234567890123_abcdefabcdef.exe",
    "req_1234567890123_abcdefabcdef.html.json",
    "main.py",
])
def test_report_rejects_malformed_or_traversal_names(name):
    res = client.get(f"/reports/{name}")
    assert res.status_code in (400, 404)  # 404 if the client normalises an encoded slash
    assert "content-disposition" not in res.headers


def test_unknown_report_is_404():
    res = client.get("/reports/req_1234567890123_abcdefabcdef.html")
    assert res.status_code == 404
    assert "expired" in res.json()["detail"]


def test_report_expires_after_retention(monkeypatch):
    now = [1000.0]
    store = reports.ReportStore(ttl_seconds=60, max_entries=10, clock=lambda: now[0])
    monkeypatch.setattr(main, "report_store", store)
    body = upload().json()
    assert client.get(body["report"]["html_url"]).status_code == 200
    now[0] += 61
    assert client.get(body["report"]["html_url"]).status_code == 404
    assert len(store) == 0


def test_report_store_caps_entries():
    now = [0.0]
    store = reports.ReportStore(ttl_seconds=3600, max_entries=2, clock=lambda: now[0])
    for i in range(3):
        now[0] += 1
        store.put(f"id{i}", {"n": i})
    assert store.get("id0") is None and store.get("id2") == {"n": 2} and len(store) == 2


def test_stored_record_holds_no_image_bytes():
    body = upload(data=png_bytes(seed=5)).json()
    record = main.report_store.get(body["analysis_id"], owner="fixture")

    def walk(v):
        if isinstance(v, (bytes, bytearray, memoryview)):
            raise AssertionError("raw bytes retained")
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        if isinstance(v, list):
            for x in v:
                walk(x)
    walk(record)
    assert not any(isinstance(v, Image.Image) for v in record.values())


# --- Invalid uploads -------------------------------------------------------------------------

def test_oversized_upload_rejected_after_read(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr(main, "MULTIPART_OVERHEAD", 10 ** 9)  # bypass the header check
    res = upload(data=png_bytes((64, 64)))
    assert res.status_code == 413 and "upload limit" in res.json()["detail"]


def test_oversized_upload_rejected_from_content_length(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)
    res = upload(data=png_bytes((128, 128)))
    assert res.status_code == 413


@pytest.mark.parametrize("ctype", ["text/html", "image/svg+xml", "application/javascript"])
def test_active_content_types_rejected(ctype):
    res = upload(data=png_bytes(), name="x.png", ctype=ctype)
    assert res.status_code == 415


def test_overlong_filename_rejected():
    assert upload(name="a" * 2000 + ".png").status_code == 400


def test_display_name_is_capped():
    body = upload(name="b" * 600 + ".png").json()
    assert len(body["input"]["file_name"]) <= reports.MAX_FILENAME_CHARS
    assert body["input"]["file_name"].endswith(".png")


@pytest.mark.parametrize("data,name,ctype,status", [
    (b"", "empty.png", "image/png", 400),
    (b"GIF89a" + b"\x00" * 20, "x.gif", "image/gif", 400),
    (b"\x89PNG\r\n\x1a\n" + b"garbage" * 8, "bad.png", "image/png", 400),
    (b"not an image", "notes.txt", "text/plain", 400),
])
def test_malformed_uploads_rejected(data, name, ctype, status):
    res = upload(data=data, name=name, ctype=ctype)
    assert res.status_code == status
    assert_no_server_paths(res.text)


def test_mismatched_extension_is_recorded_not_trusted():
    buf = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(buf, format="PNG")
    body = upload(data=buf.getvalue(), name="photo.jpg", ctype="image/jpeg").json()
    assert body["input"]["detected_format"] == "PNG"
    assert body["input"]["extension_matches_format"] is False
    assert body["branch_results"]["jpeg_dl"]["applicable"] is False


# --- Missing or failing detectors ------------------------------------------------------------

def test_missing_spatial_model_is_reported_not_scored(fixed_branches):
    def untrained(rgb_np, model_path=None, tiled=True):
        out = _fake_spatial(0.73)(rgb_np)
        out["weights_loaded"] = False
        return out
    fixed_branches(spatial=untrained)
    body = upload().json()

    assert body["degraded"] is True
    row = next(d for d in body["assessment"]["detectors"] if d["branch"] == "spatial_dl")
    assert row["status"] == "excluded" and row["score"] is None
    assert "no trained spatial checkpoint" in row["reason"]
    assert body["fusion_weights"] == {"classical": 1.0}
    assert body["explanation"]["gradcam_b64"] == ""

    report = client.get(body["report"]["json_url"]).json()
    assert any(f["branch"] == "spatial_dl" and f["status"] == "excluded" for f in report["failures"])
    assert report["explainability"]["gradcam_png"] is None
    assert report["limitations"][0].startswith("Degraded analysis")
    assert "0.73" not in json.dumps(report["detectors"])  # untrained output is never shown as a score
    html = client.get(body["report"]["html_url"]).text
    assert "No Grad-CAM image is available" in html and "excluded" in html


def test_failing_detector_error_is_redacted(fixed_branches):
    secret = os.path.join(PROJECT_ROOT, "models", "spatial_srnet.pt")

    def broken(rgb_np, model_path=None, tiled=True):
        raise FileNotFoundError(f"checkpoint unreadable: '{secret}' (also C:\\Users\\svc\\x.pt)")
    fixed_branches(spatial=broken)
    res = upload()
    assert res.status_code == 200
    body = res.json()
    row = next(d for d in body["assessment"]["detectors"] if d["branch"] == "spatial_dl")
    assert row["status"] == "failed" and row["score"] is None and "<path>" in row["reason"]
    assert_no_server_paths(res.text)
    for url in body["report"].values():
        if isinstance(url, str) and url.startswith("/reports/"):
            assert_no_server_paths(client.get(url).text)


def test_all_detectors_failing_is_503_without_verdict(fixed_branches):
    def broken_classical(luma):
        raise RuntimeError(f"failed reading {PROJECT_ROOT}\\tmp\\cache")

    def broken_spatial(rgb_np, model_path=None, tiled=True):
        raise RuntimeError("no model")
    fixed_branches(spatial=broken_spatial, classical=broken_classical)
    res = upload()
    assert res.status_code == 503
    assert "no verdict" in res.json()["detail"]
    assert_no_server_paths(res.text)


def test_internal_error_hides_details(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret token at D:\\internal\\config.yaml")
    monkeypatch.setattr(main.detector, "analyze", boom)
    res = upload()
    assert res.status_code == 500
    assert "secret" not in res.text and "internal\\config" not in res.text
    assert re.search(r"req_[0-9]{13}_[0-9a-f]{12}", res.json()["detail"])


# --- Unit: redaction, sanitising, retention, provenance --------------------------------------

@pytest.mark.parametrize("text,leaked", [
    (f"cannot open '{PROJECT_ROOT}\\models\\a.pt'", "models\\a.pt"),
    ("cannot open 'D:\\stagno mp\\models\\a.pt' now", "stagno"),
    ("file C:\\Users\\svc\\x.pt missing", "Users"),
    ("open /home/svc/app/models/a.pt failed", "/home/svc"),
    ("\\\\server\\share\\weights.pt", "server"),
])
def test_redact_paths_removes_server_paths(text, leaked):
    out = reports.redact_paths(text)
    assert leaked not in out
    assert "<path>" in out or "<app>" in out


def test_redact_paths_keeps_urls_and_data():
    data_url = "data:image/png;base64,ab+/usr/cd=="
    value = {"gradcam_url": "/explain/req_1.png", "b64": data_url, "n": 0.5,
             "formula": "confidence = sum_i(w_i * s_i), w_i = W_i / sum_{j available} W_j"}
    assert reports.redact_paths(value) == value


@pytest.mark.parametrize("raw,expected", [
    ("../../etc/passwd.png", "passwd.png"),
    ("C:\\Users\\me\\Desktop\\shot.png", "shot.png"),
    ("bad\x00name\x1f.png", "badname.png"),
    ("", "unnamed upload"),
    ("..", "unnamed upload"),
])
def test_sanitize_filename(raw, expected):
    assert reports.sanitize_filename(raw) == expected


def test_report_filename_validates_id():
    assert reports.report_filename("req_1234567890123_abcdefabcdef", "html") == \
        "stegoshield-report-req_1234567890123_abcdefabcdef.html"
    for bad in ("../x", "req_1", "req_1234567890123_abcdefabcdef/.."):
        with pytest.raises(ValueError):
            reports.report_filename(bad, "html")
    with pytest.raises(ValueError):
        reports.report_filename("req_1234567890123_abcdefabcdef", "exe")


def test_prune_expired_files_only_removes_old_generated_pngs(tmp_path):
    now = time.time()
    old = tmp_path / "req_1234567890123_abcdefabcdef.png"
    legacy = tmp_path / "req_1234567890123.png"
    fresh = tmp_path / "req_9999999999999_abcdefabcdef.png"
    unrelated = tmp_path / "keep_me.png"
    for f in (old, legacy, fresh, unrelated):
        f.write_bytes(b"x")
    for f in (old, legacy, unrelated):
        os.utime(f, (now - 7200, now - 7200))
    assert reports.prune_expired_files(str(tmp_path), 3600, now=now) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted([fresh.name, unrelated.name])


def test_expired_explain_png_not_served():
    os.makedirs(main.EXPLAIN_DIR, exist_ok=True)
    path = os.path.join(main.EXPLAIN_DIR, "test_expired_req.png")
    Image.new("RGB", (8, 8)).save(path)
    old = time.time() - reports.RETENTION_SECONDS - 60
    os.utime(path, (old, old))
    try:
        assert client.get("/explain/test_expired_req.png").status_code == 404
    finally:
        os.remove(path)


def test_checkpoint_provenance_missing_reports_name_only():
    info = reports.checkpoint_provenance(os.path.join(PROJECT_ROOT, "models", "nope.pt"))
    assert info == {"file": "nope.pt", "present": False}


def test_dataset_provenance_from_configured_file(monkeypatch, tmp_path):
    f = tmp_path / "prov.json"
    f.write_text(json.dumps({"dataset": "StegoShield PNG script payloads", "split_seed": 42,
                             "nested": {"ignored": True}, "source": f"{PROJECT_ROOT}\\dataset"}))
    monkeypatch.setenv(reports.PROVENANCE_FILE_ENV, str(f))
    prov = reports.dataset_provenance()
    assert prov["configured"] is True
    assert prov["fields"]["dataset"] == "StegoShield PNG script payloads"
    assert prov["fields"]["split_seed"] == 42 and "nested" not in prov["fields"]
    assert PROJECT_ROOT not in prov["fields"]["source"]

    monkeypatch.setenv(reports.PROVENANCE_FILE_ENV, str(tmp_path / "absent.json"))
    assert reports.dataset_provenance()["configured"] is False


def test_assessment_labels_match_verdicts():
    for verdict, label in [("STEGO_DETECTED", "STEGO DETECTED"), ("CLEAN", "NO STEGO DETECTED"),
                           ("UNCERTAIN", "UNCERTAIN")]:
        result = {"verdict": verdict, "branch_results": {}, "fusion": {"thresholds": {}}}
        assert reports.build_assessment(result)["verdict_label"] == label
