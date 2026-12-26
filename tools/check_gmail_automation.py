"""Run the mail scanner with a local API and a dedicated Gmail test folder."""

import argparse
from contextlib import contextmanager, redirect_stdout
from email.message import EmailMessage
from email.utils import make_msgid
from getpass import getpass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic, sleep
from uuid import uuid4

import httpx
import numpy as np
from PIL import Image
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import email_scanner


def fixture_message(address):
    msg = EmailMessage()
    msg["From"] = msg["To"] = address
    msg["Message-ID"] = make_msgid()
    msg["Subject"] = "StegoShield Gmail acceptance test"
    msg.set_content("Automated attachment and alert test.")
    clean = BytesIO()
    y, x = np.indices((512, 512))
    pixels = (120 + 45 * np.sin(x / 41) * np.cos(y / 51)).astype(np.uint8)
    Image.fromarray(pixels).convert("RGB").save(clean, "PNG")
    msg.add_attachment(clean.getvalue(), maintype="image", subtype="png", filename="clean.png")
    jpeg = BytesIO()
    Image.new("RGB", (640, 480), (20, 100, 170)).save(jpeg, "JPEG", subsampling=2)
    msg.add_attachment(jpeg.getvalue(), maintype="image", subtype="jpeg", filename="uncertain.jpg")
    msg.add_attachment(b"This attachment should be ignored.", maintype="application",
                       subtype="octet-stream", filename="ignore.bin")
    return msg.as_bytes()


class LocalMailbox:
    def __init__(self, message):
        self.message = message

    def search(self, *args):
        return "OK", [b"1"]

    def fetch(self, *args):
        return "OK", [(b"1", self.message)]

    def store(self, *args):
        return "OK", [b"1"]


@contextmanager
def mailbox(use_gmail):
    if not use_gmail:
        yield LocalMailbox(fixture_message("test@example.invalid")), lambda: None
        return
    address = input("Dedicated Gmail test address: ").strip()
    password = getpass("Gmail app password (hidden): ").replace(" ", "")
    folder = "StegoShield-QA-" + uuid4().hex[:10]
    connection = email_scanner.connect("imap.gmail.com", address, password, "INBOX")
    try:
        if connection.create(folder)[0] != "OK":
            raise RuntimeError("Could not create the dedicated Gmail test folder")
        if connection.append(folder, None, None, fixture_message(address))[0] != "OK":
            raise RuntimeError("Could not insert the Gmail test message")
        if connection.select(folder)[0] != "OK":
            raise RuntimeError("Could not open the Gmail test folder")
        print(f"Gmail test folder created: {folder}", flush=True)

        def mark_unread():
            if connection.store("1", "-FLAGS", "\\Seen")[0] != "OK":
                raise RuntimeError("Could not mark the Gmail test fixture unread")

        yield connection, mark_unread
    finally:
        connection.logout()


@contextmanager
def local_services(alerts):
    from app.main import app
    from app.access import Access, digest
    from unittest.mock import patch
    import os
    import secrets
    secret = secrets.token_urlsafe(32)
    guard = Access({"scanner": digest(secret)})

    class AlertHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert "Authorization" not in self.headers
            message = self.rfile.read(int(self.headers["Content-Length"]))
            alerts.append((self.headers["Title"], message.decode("utf-8")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    with patch.object(app.state, "access", guard), patch.dict(os.environ, {"STEGOSHIELD_API_TOKEN": "scanner:" + secret}), socket.socket() as listener, ThreadingHTTPServer(("127.0.0.1", 0), AlertHandler) as receiver:
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
        api_thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        alert_thread = Thread(target=receiver.serve_forever, daemon=True)
        api_thread.start()
        alert_thread.start()
        try:
            deadline = monotonic() + 30
            while not server.started and api_thread.is_alive() and monotonic() < deadline:
                sleep(0.1)
            if not server.started:
                raise RuntimeError("Local analysis API failed to start")
            yield f"http://127.0.0.1:{listener.getsockname()[1]}", f"http://127.0.0.1:{receiver.server_port}/alerts"
        finally:
            server.should_exit = True
            api_thread.join(timeout=10)
            receiver.shutdown()
            alert_thread.join(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gmail", action="store_true", help="Use a dedicated Gmail account and prompt for its app password")
    args = parser.parse_args()
    alerts = []
    output = StringIO()
    with TemporaryDirectory(dir=ROOT / "reports") as scratch:
        email_scanner.STATE_FILE = Path(scratch) / "state.json"
        email_scanner.RESULTS_LOG = Path(scratch) / "results.jsonl"
        with local_services(alerts) as (api, notify), mailbox(args.gmail) as (imap, mark_unread):
            with httpx.Client(trust_env=False) as client, redirect_stdout(output):
                client.get(f"{api}/ready", timeout=30).raise_for_status()
                assert email_scanner.scan_once(imap, client, api, notify) == 2
                mark_unread()
                assert email_scanner.scan_once(imap, client, api, notify) == 0
        rows = [json.loads(line) for line in email_scanner.RESULTS_LOG.read_text(encoding="utf-8").splitlines()]
    verdicts = {row["file"]: row["verdict"] for row in rows}
    assert verdicts == {"clean.png": "CLEAN", "uncertain.jpg": "UNCERTAIN"}, verdicts
    assert len(rows) == 2 and all(row["analysis_id"] for row in rows)
    assert len(alerts) == 1 and alerts[0][0] == "Image inconclusive" and "uncertain.jpg" in alerts[0][1], alerts
    assert "*** Image inconclusive ***" in output.getvalue()
    print(json.dumps({"mailbox": "Gmail" if args.gmail else "local fixture", "verdicts": verdicts,
                      "duplicate_requests": 0, "http_alerts_received": len(alerts),
                      "ignored_attachments": 1}, indent=2))


if __name__ == "__main__":
    main()
