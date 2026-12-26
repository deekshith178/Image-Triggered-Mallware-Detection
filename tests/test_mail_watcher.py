"""
Offline tests for automation/stego_mail_watcher.py: a fake StegoShield API (local HTTP
server returning the real /analyze response shape), a fake IMAP mailbox and a fake SMTP
server. No network, no model, no mail account needed.
"""

import importlib.util
import json
import re
import threading
from email.message import EmailMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

WATCHER_PATH = Path(__file__).resolve().parents[1] / "automation" / "stego_mail_watcher.py"
spec = importlib.util.spec_from_file_location("stego_mail_watcher", WATCHER_PATH)
smw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smw)


def test_scanner_access_header_and_retry(monkeypatch):
    import secrets
    token = "scanner:" + secrets.token_urlsafe(32)
    with pytest.raises(ValueError):
        smw.StegoAPI("http://example.invalid", 3, token)
    api = smw.StegoAPI("http://127.0.0.1:8765", 3, token)
    def throttled(req, timeout):
        assert req.get_header("Authorization") == "Bearer " + token
        assert "Authorization" not in req.headers
        raise smw.urllib.error.HTTPError(req.full_url, 429, "busy", {}, None)
    monkeypatch.setattr(smw.urllib.request, "urlopen", throttled)
    with pytest.raises(smw.ApiDown):
        api.analyze("sample.png", b"image", "image/png")


@pytest.mark.parametrize("paused", [True, False, "false", None])
def test_dashboard_control_requires_boolean(monkeypatch, paused):
    from io import BytesIO
    import secrets
    api = smw.StegoAPI("http://127.0.0.1:8000", 3, "scanner:" + secrets.token_urlsafe(32))

    def poll(request):
        assert request.get_method() == "POST"
        assert request.selector == "/mail/control/poll"
        return BytesIO(json.dumps({"enabled": True, "paused": paused}).encode())

    monkeypatch.setattr(api, "_open", poll)
    if isinstance(paused, bool):
        assert api.dashboard_paused() is paused
    else:
        with pytest.raises(smw.ApiDown):
            api.dashboard_paused()


class FakeApi(BaseHTTPRequestHandler):
    """Verdict chosen from the uploaded file name."""

    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, b'{"decision_policy": {"name": "abstain-v2"}}')
        if self.path.startswith("/reports/req_"):
            return self._send(200, b"<html>report</html>", "text/html")
        self._send(404, b"{}")

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        name = re.search(rb'filename="([^"]+)"', body).group(1).decode()
        if self.path == "/disarm":
            return self._send(200, b"\x89PNG disarmed", "image/png")
        if self.path != "/analyze":
            return self._send(404, b"{}")
        if name.endswith(".gif"):
            return self._send(415, b'{"detail": "unsupported"}')
        if "stego" in name:
            r = {"verdict": "STEGO_DETECTED", "confidence": 0.93,
                 "analysis_id": "req_1700000000000_aaaaaaaaaaaa",
                 "threat_analysis": {"applicable": True, "payload_found": True,
                                     "content_type": "powershell", "risk_level": "high",
                                     "attack_techniques": [{"id": "T1027.003"}, {"id": "T1059.001"}]}}
        elif name.endswith(".jpg"):
            r = {"verdict": "UNCERTAIN", "confidence": 0.4,
                 "analysis_id": "req_1700000000001_aaaaaaaaaaaa",
                 "decision": {"uncertainty_reasons": ["unsupported_input"]},
                 "threat_analysis": {"applicable": False, "payload_found": False}}
        else:
            r = {"verdict": "CLEAN", "confidence": 0.29,
                 "analysis_id": "req_1700000000002_aaaaaaaaaaaa",
                 "threat_analysis": {"applicable": True, "payload_found": False}}
        self._send(200, json.dumps(r).encode())


def make_mail(uid, sender, attachments, extra_headers=None):
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = sender, "me@example.com", f"msg {uid}"
    m["Message-ID"] = f"<{uid}@example.com>"
    for k, v in (extra_headers or {}).items():
        m[k] = v
    m.set_content("hello")
    for name, subtype in attachments:
        m.add_attachment(b"\x89PNG fake " + name.encode(), maintype="image", subtype=subtype,
                         filename=name)
    return m.as_bytes()


@pytest.fixture
def env(tmp_path, monkeypatch):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    mails = {
        b"1": make_mail(1, "a@example.com", [("cat_stego.png", "png"), ("dog.png", "png")]),
        b"2": make_mail(2, "b@example.com", [("photo.jpg", "jpeg")]),
        b"3": make_mail(3, "c@example.com", []),
        b"4": make_mail(4, "d@example.com", [("anim.gif", "gif")]),
        b"5": make_mail(5, "me@example.com", [("x_stego.png", "png")],
                        {smw.ALERT_HEADER: "1"}),
    }
    labels, sent = [], []

    class FakeIMAP:
        def __init__(self, host, port, *, ssl_context, timeout):
            assert ssl_context.check_hostname and timeout == 30
            pass

        def login(self, user, pw):
            pass

        def status(self, folder, what):
            return "OK", [b'"INBOX" (UIDVALIDITY 77)']

        def select(self, folder):
            return "OK", [b"5"]

        def uid(self, cmd, *args):
            if cmd == "SEARCH":
                return "OK", [b" ".join(mails)]
            if cmd == "FETCH":
                return "OK", [(b"1 (BODY[] {n}", mails[args[0]]), b")"]
            if cmd == "STORE":
                labels.append((args[0], args[2]))
                return "OK", [b""]

        def logout(self):
            pass

    class FakeSMTP:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def login(self, user, pw):
            pass

        def send_message(self, m):
            sent.append(m)

    monkeypatch.setattr(smw.imaplib, "IMAP4_SSL", FakeIMAP)
    monkeypatch.setattr(smw.smtplib, "SMTP_SSL", FakeSMTP)
    cfg_file = tmp_path / "watcher.env"
    cfg_file.write_text(
        "MAIL_USER=me@example.com\nMAIL_APP_PASSWORD=x\n"
        f"STEGO_API_URL=http://127.0.0.1:{srv.server_port}\nDATA_DIR={tmp_path / 'data'}\n",
        encoding="utf-8")
    watcher = smw.Watcher(smw.Config(cfg_file))
    yield watcher, mails, labels, sent, srv
    watcher.store.db.close()
    srv.shutdown()
    srv.server_close()


def outcomes(watcher):
    return dict(watcher.store.db.execute("SELECT msg_key, outcome FROM processed"))


def result(watcher, filename):
    cur = watcher.store.db.execute("SELECT * FROM results WHERE filename=?", (filename,))
    cols = [c[0] for c in cur.description]
    return dict(zip(cols, cur.fetchone()))


def test_full_cycle_verdicts_and_dedup(env):
    watcher, _, _, _, _ = env
    assert watcher.run_cycle() == 3
    assert watcher.run_cycle() == 0  # everything remembered
    assert outcomes(watcher) == {
        "INBOX:77:1": "STEGO_DETECTED",  # worst of stego + clean
        "INBOX:77:2": "UNCERTAIN",
        "INBOX:77:3": "no_images",
        "INBOX:77:4": "ERROR",
        "INBOX:77:5": "skipped",  # own alert mail
    }


def test_stego_image_is_quarantined_disarmed_and_reported(env):
    watcher = env[0]
    watcher.run_cycle()
    r = result(watcher, "cat_stego.png")
    assert (r["verdict"], r["triage"], r["payload_type"], r["attack"]) == \
        ("STEGO_DETECTED", "high", "powershell", "T1027.003,T1059.001")
    assert r["quarantine_path"].endswith(".quarantined") and Path(r["quarantine_path"]).exists()
    assert Path(r["disarmed_path"]).read_bytes() == b"\x89PNG disarmed"
    assert Path(r["report_path"]).exists()


def test_clean_image_saves_nothing(env):
    watcher = env[0]
    watcher.run_cycle()
    r = result(watcher, "dog.png")
    assert r["verdict"] == "CLEAN"
    assert r["triage"] is None and r["quarantine_path"] is None and r["report_path"] is None


def test_unsupported_format_is_an_error_not_clean(env):
    watcher = env[0]
    watcher.run_cycle()
    r = result(watcher, "anim.gif")
    assert r["verdict"] == "ERROR" and "415" in r["error"]


def test_alerts_labels_and_csv(env):
    watcher, _, labels, sent, _ = env
    watcher.run_cycle()
    assert [m["Subject"].split(":")[0] for m in sent] == \
        ["[StegoShield] STEGO_DETECTED", "[StegoShield] UNCERTAIN", "[StegoShield] ERROR"]
    assert all(m[smw.ALERT_HEADER] == "1" for m in sent)
    body = sent[0].get_body(("plain",)).get_content()
    assert "risk high" in body and "ATT&CK: T1027.003,T1059.001" in body
    names = [p.get_filename() for p in sent[0].iter_attachments()]
    assert any(n.endswith(".html") for n in names) and any(n.endswith(".disarmed.png") for n in names)
    assert (b"1", '("StegoShield/STEGO_DETECTED")') in labels
    assert (watcher.cfg.data_dir / "results.csv").exists()


def test_api_down_leaves_mail_for_retry(env):
    watcher, mails, _, _, srv = env
    watcher.run_cycle()
    mails[b"6"] = make_mail(6, "e@example.com", [("z.png", "png")])
    srv.shutdown()
    srv.server_close()
    with pytest.raises(smw.ApiDown):
        watcher.run_cycle()
    assert not watcher.store.seen("INBOX:77:6")
