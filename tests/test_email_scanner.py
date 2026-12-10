"""tools/email_scanner.py: finds image attachments, calls /analyze, alerts as designed, never repeats a message."""
import importlib.util
import io
import json
from email.message import EmailMessage
from pathlib import Path

import httpx
import pytest
from PIL import Image

PATH = Path(__file__).resolve().parents[1] / "tools" / "email_scanner.py"
spec = importlib.util.spec_from_file_location("email_scanner", PATH)
scanner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scanner)


def png_bytes():
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, "PNG")
    return buf.getvalue()


def make_mail(attachments, message_id="<a@x>"):
    msg = EmailMessage()
    msg["From"], msg["Subject"], msg["Message-ID"] = "sender@example.com", "photos", message_id
    msg.set_content("see attached")
    for name, maintype, subtype, data in attachments:
        msg.add_attachment(data, maintype=maintype, subtype=subtype, filename=name)
    return msg.as_bytes()


class FakeImap:
    def __init__(self, mails):
        self.mails, self.seen = mails, []

    def search(self, charset, criterion):
        assert criterion == "UNSEEN"
        return "OK", [b" ".join(str(i + 1).encode() for i in range(len(self.mails)))]

    def fetch(self, num, parts):
        assert "PEEK" in parts  # reading must not mark the mail as read
        return "OK", [(b"1 (BODY[] {1}", self.mails[int(num) - 1]), b")"]

    def store(self, num, op, flag):
        self.seen.append(int(num))


def api(verdicts):
    """Mock StegoShield: answers each /analyze call with the next verdict."""
    calls = []

    def handler(request):
        if request.url.path == "/analyze":
            calls.append(request)
            v = verdicts[len(calls) - 1]
            return httpx.Response(200, json={"verdict": v, "confidence": 0.7, "analysis_id": f"req_{len(calls)}",
                                             "assessment": {"verdict_label": v}, "decision": {"reasons": []}})
        return httpx.Response(404)
    return httpx.Client(transport=httpx.MockTransport(handler)), calls


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(scanner, "RESULTS_LOG", tmp_path / "results.jsonl")
    monkeypatch.setattr(scanner, "STATE_FILE", tmp_path / "state.json")
    monkeypatch.setattr(scanner.sys, "platform", "linux")  # no balloon notification in tests
    alerts = []
    monkeypatch.setattr(scanner, "notify", lambda *a: alerts.append(a[0]))
    return alerts


def test_only_real_images_are_found():
    mail = make_mail([("a.png", "image", "png", png_bytes()),
                      ("doc.pdf", "application", "pdf", b"%PDF-1.4 hello"),
                      ("fake.png", "image", "png", b"not an image at all"),
                      ("renamed.bin", "application", "octet-stream", png_bytes())])
    import email
    from email import policy
    found = scanner.image_attachments(email.message_from_bytes(mail, policy=policy.default))
    assert [n for n, _ in found] == ["a.png"]  # wrong type, wrong bytes and non-image names are skipped


def test_alerts_for_stego_and_uncertain_but_not_clean(isolated):
    mails = [make_mail([("1.png", "image", "png", png_bytes()), ("2.png", "image", "png", png_bytes() + b"\0")], "<1>"),
             make_mail([("3.png", "image", "png", png_bytes() + b"\1")], "<2>")]
    client, calls = api(["STEGO_DETECTED", "CLEAN", "UNCERTAIN"])
    imap = FakeImap(mails)
    assert scanner.scan_once(imap, client, "http://api", None, state=set()) == 3
    assert isolated == ["Hidden data detected", "Image inconclusive"]  # CLEAN stays quiet
    assert imap.seen == [1, 2]  # both mails marked read after checking
    assert all(b'name="file"' in c.content for c in calls)
    rows = [json.loads(l) for l in scanner.RESULTS_LOG.read_text().splitlines()]
    assert [r["verdict"] for r in rows] == ["STEGO_DETECTED", "CLEAN", "UNCERTAIN"]
    assert all(r["sha256"] and "payload" not in r for r in rows)


def test_a_message_is_never_checked_twice(isolated):
    mails = [make_mail([("1.png", "image", "png", png_bytes())], "<same>")]
    client, calls = api(["CLEAN", "CLEAN"])
    state = set()
    scanner.scan_once(FakeImap(mails), client, "http://api", None, state=state)
    scanner.scan_once(FakeImap(mails), client, "http://api", None, state=state)
    assert len(calls) == 1


def test_unreachable_service_is_an_alert_not_a_crash(isolated):
    def boom(request):
        raise httpx.ConnectError("down")
    client = httpx.Client(transport=httpx.MockTransport(boom))
    n = scanner.scan_once(FakeImap([make_mail([("1.png", "image", "png", png_bytes())])]), client, "http://api", None, state=set())
    assert n == 1 and isolated == ["Image could not be checked"]


def test_dry_run_sends_nothing_and_marks_nothing(isolated):
    client, calls = api([])
    imap = FakeImap([make_mail([("1.png", "image", "png", png_bytes())])])
    scanner.scan_once(imap, client, "http://api", None, dry_run=True, state=set())
    assert calls == [] and imap.seen == []


def test_message_text_for_an_alert():
    title, message, priority = scanner.describe({"verdict": "UNCERTAIN", "confidence": 0.31, "assessment": {"verdict_label": "UNCERTAIN"},
                                                 "decision": {"reasons": [{"title": "Unsupported input", "blocking": True}]}},
                                                "a@b.c", "hi", "x.png")
    assert title == "Image inconclusive" and priority == 3
    assert "x.png" in message and "Unsupported input" in message and "0.31" in message


def test_missing_settings_are_reported(monkeypatch, capsys):
    for k in ("STEGOSHIELD_MAIL_HOST", "STEGOSHIELD_MAIL_USER", "STEGOSHIELD_MAIL_PASSWORD"):
        monkeypatch.delenv(k, raising=False)
    assert scanner.main(["--once"]) == 2
    assert "STEGOSHIELD_MAIL_PASSWORD" in capsys.readouterr().err
