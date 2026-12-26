#!/usr/bin/env python3
"""StegoShield mail watcher.

Watches a mailbox (Gmail by default) over IMAP. Every image attached to a new
email is sent to the StegoShield API (POST /analyze). Results are logged,
the email is labelled, and an alert email (with the HTML report and a disarmed
copy) is sent for STEGO_DETECTED / UNCERTAIN verdicts. No human step needed.

Standard library only (Python 3.9+). Configuration: watcher.env next to this file
(copy watcher.env.example). See SETUP.md.

Safety rule carried over from the project: payload text is never written,
logged or mailed. Only verdicts, scores, triage level and hashes are stored.
"""
from __future__ import annotations

import argparse
import csv
import email
import email.policy
import hashlib
import imaplib
import ssl
import json
import logging
import logging.handlers
import mimetypes
import os
import re
import smtplib
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import date, datetime, timedelta
from email.message import EmailMessage
from email.utils import make_msgid, parseaddr
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# API accepts PNG, JPEG, BMP, PGM/PPM (app/image_validation.py SUPPORTED_FORMATS).
# GIF/WebP/TIFF are still sent so they are reported as ERROR (415) instead of ignored.
IMAGE_EXT = {".png", ".bmp", ".jpg", ".jpeg", ".pgm", ".ppm", ".gif", ".webp", ".tif", ".tiff"}
SKIP_TYPES = {"image/svg+xml"}  # the API rejects SVG (415)
ALERT_HEADER = "X-StegoShield-Alert"
SEVERITY = {"STEGO_DETECTED": 3, "UNCERTAIN": 2, "ERROR": 1, "CLEAN": 0}

DEFAULTS = {
    "MAIL_IMAP_HOST": "imap.gmail.com",
    "MAIL_IMAP_PORT": "993",
    "MAIL_USER": "",
    "MAIL_APP_PASSWORD": "",
    "MAIL_FOLDER": "INBOX",
    "MAIL_LOOKBACK_DAYS": "2",
    "MAIL_ONLY_FROM": "",
    "MAIL_MARK_SEEN": "false",
    "MAIL_LABEL_RESULTS": "true",
    "SMTP_HOST": "smtp.gmail.com",
    "SMTP_PORT": "465",
    "ALERT_TO": "",
    "ALERT_ON": "STEGO_DETECTED,UNCERTAIN,ERROR",
    "ALERT_ATTACH_REPORT": "true",
    "ALERT_ATTACH_DISARMED": "true",
    "REPLY_TO_SENDER": "false",
    "STEGO_API_URL": "http://127.0.0.1:8765",
    "STEGOSHIELD_API_TOKEN": "",
    "STEGO_DASHBOARD_CONTROL": "false",
    "STEGO_API_TIMEOUT": "300",
    "STEGO_MAX_MB": "20",
    "POLL_SECONDS": "60",
    "DATA_DIR": "data",
}

log = logging.getLogger("stegomail")


# --------------------------------------------------------------------------- config
class Config:
    def __init__(self, env_path: Path):
        values = dict(DEFAULTS)
        if env_path.exists():
            for line in env_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                values[key.strip()] = val.strip().strip('"').strip("'")
        for key in list(values):
            if key in os.environ:
                values[key] = os.environ[key]
        self.v = values
        data = Path(values["DATA_DIR"])
        self.data_dir = data if data.is_absolute() else BASE_DIR / data

    def s(self, key: str) -> str:
        return self.v.get(key, "")

    def i(self, key: str) -> int:
        return int(self.v[key])

    def b(self, key: str) -> bool:
        return self.v.get(key, "").strip().lower() in {"1", "true", "yes", "on"}

    def lst(self, key: str) -> list[str]:
        return [x.strip() for x in self.v.get(key, "").split(",") if x.strip()]

    @property
    def is_gmail(self) -> bool:
        return "gmail" in self.s("MAIL_IMAP_HOST").lower()


# --------------------------------------------------------------------------- storage
class Store:
    def __init__(self, data_dir: Path):
        data_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(data_dir / "watcher.sqlite3"))
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS processed(
                msg_key TEXT PRIMARY KEY, processed_at TEXT, outcome TEXT);
            CREATE TABLE IF NOT EXISTS results(
                id INTEGER PRIMARY KEY AUTOINCREMENT, checked_at TEXT, msg_key TEXT,
                sender TEXT, subject TEXT, filename TEXT, sha256 TEXT, size INTEGER,
                verdict TEXT, confidence REAL, triage TEXT, payload_type TEXT, attack TEXT,
                uncertainty TEXT, analysis_id TEXT, report_path TEXT,
                quarantine_path TEXT, disarmed_path TEXT, error TEXT);
            """
        )
        self.csv_path = data_dir / "results.csv"

    def seen(self, key: str) -> bool:
        return self.db.execute("SELECT 1 FROM processed WHERE msg_key=?", (key,)).fetchone() is not None

    def mark(self, key: str, outcome: str) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO processed VALUES(?,?,?)",
            (key, datetime.now().isoformat(timespec="seconds"), outcome),
        )
        self.db.commit()

    def add_result(self, row: dict) -> None:
        cols = list(row)
        self.db.execute(
            f"INSERT INTO results({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
            [row[c] for c in cols],
        )
        self.db.commit()
        new = not self.csv_path.exists()
        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            if new:
                w.writeheader()
            w.writerow(row)


# --------------------------------------------------------------------------- API client
class ApiDown(Exception):
    """API not reachable (or model not loaded): leave the email for the next cycle."""


class StegoAPI:
    def __init__(self, base: str, timeout: int, token: str = ""):
        self.base = base.rstrip("/")
        self.timeout = timeout
        self.token = token
        target = urllib.parse.urlsplit(base)
        if token and not (target.scheme == "https" or
                          (target.scheme == "http" and target.hostname in ("127.0.0.1", "::1", "localhost"))):
            raise ValueError("The watcher requires HTTPS outside loopback.")

    def _open(self, req):
        if self.token:
            req.add_unredirected_header("Authorization", "Bearer " + self.token)
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429, 502, 503, 504):
                raise ApiDown(f"API returned {e.code}") from e
            raise
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise ApiDown(str(e)) from e

    def dashboard_paused(self):
        request = urllib.request.Request(self.base + "/mail/control/poll", data=b"", method="POST")
        try:
            with self._open(request) as response:
                state = json.load(response)
            if state.get("enabled") is not True or not isinstance(state.get("paused"), bool):
                raise ApiDown("Dashboard controls unavailable.")
            return state["paused"]
        except (ValueError, urllib.error.HTTPError, AttributeError) as exc:
            raise ApiDown("Unable to check the dashboard pause flag.") from exc

    def _post_file(self, path: str, filename: str, data: bytes, ctype: str):
        boundary = uuid.uuid4().hex
        head = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode()
        body = head + data + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            self.base + path, data=body, method="POST",
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with self._open(req) as r:
            return r.read(), dict(r.headers)

    def health(self) -> dict:
        if self.token:
            with self._open(urllib.request.Request(self.base + "/auth/me")) as r:
                r.read()
        with self._open(urllib.request.Request(self.base + "/health")) as r:
            return json.loads(r.read())

    def analyze(self, filename, data, ctype) -> dict:
        body, _ = self._post_file("/analyze", filename, data, ctype)
        return json.loads(body)

    def disarm(self, filename, data, ctype):
        return self._post_file("/disarm", filename, data, ctype)

    def report_html(self, analysis_id, filename, data, ctype) -> bytes:
        if analysis_id:
            try:
                url = f"{self.base}/reports/{urllib.parse.quote(analysis_id)}.html"
                with self._open(urllib.request.Request(url)) as r:
                    return r.read()
            except urllib.error.HTTPError:
                pass  # expired / restarted API: fall back to the stateless endpoint
        body, _ = self._post_file("/report?format=html", filename, data, ctype)
        return body


# --------------------------------------------------------------------------- helpers
def find_key(obj, names, depth=0):
    """First scalar value under any of `names` anywhere in a JSON tree."""
    if depth > 6:
        return None
    if isinstance(obj, dict):
        for n in names:
            v = obj.get(n)
            if v is not None and not isinstance(v, (dict, list)):
                return v
        for v in obj.values():
            r = find_key(v, names, depth + 1)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = find_key(v, names, depth + 1)
            if r is not None:
                return r
    return None


def safe_name(name: str) -> str:
    name = Path(name.replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name).strip("._") or "image"
    return name[:100]


def image_parts(msg):
    for part in msg.walk():
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        fname = part.get_filename() or ""
        ext = Path(fname).suffix.lower()
        if ctype in SKIP_TYPES or ext == ".svg":
            continue
        if ctype.startswith("image/") or ext in IMAGE_EXT:
            data = part.get_payload(decode=True)
            if not data:
                continue
            if not fname:
                fname = "inline" + (mimetypes.guess_extension(ctype) or ".img")
            if not ctype.startswith("image/"):
                ctype = mimetypes.guess_type(fname)[0] or "application/octet-stream"
            yield safe_name(fname), ctype, data


# --------------------------------------------------------------------------- watcher
class Watcher:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.store = Store(cfg.data_dir)
        self.api = StegoAPI(cfg.s("STEGO_API_URL"), cfg.i("STEGO_API_TIMEOUT"),
                            cfg.s("STEGOSHIELD_API_TOKEN"))
        for sub in ("quarantine", "disarmed", "reports"):
            (cfg.data_dir / sub).mkdir(parents=True, exist_ok=True)

    # ---- IMAP
    def connect(self) -> imaplib.IMAP4_SSL:
        imap = imaplib.IMAP4_SSL(self.cfg.s("MAIL_IMAP_HOST"), self.cfg.i("MAIL_IMAP_PORT"),
                                  ssl_context=ssl.create_default_context(), timeout=30)
        imap.login(self.cfg.s("MAIL_USER"), self.cfg.s("MAIL_APP_PASSWORD"))
        return imap

    def run_cycle(self) -> int:
        cfg = self.cfg
        folder = '"%s"' % cfg.s("MAIL_FOLDER").replace('"', "")
        imap = self.connect()
        handled = 0
        try:
            _, st = imap.status(folder, "(UIDVALIDITY)")
            m = re.search(rb"UIDVALIDITY (\d+)", st[0] or b"")
            uidvalidity = m.group(1).decode() if m else "0"
            imap.select(folder)
            since = (date.today() - timedelta(days=cfg.i("MAIL_LOOKBACK_DAYS"))).strftime("%d-%b-%Y")
            _, data = imap.uid("SEARCH", None, "SINCE", since)
            for uid in (data[0] or b"").split():
                key = f"{cfg.s('MAIL_FOLDER')}:{uidvalidity}:{uid.decode()}"
                if self.store.seen(key):
                    continue
                _, fetched = imap.uid("FETCH", uid, "(BODY.PEEK[])")
                raw = next((p[1] for p in fetched if isinstance(p, tuple)), None)
                if raw is None:
                    continue
                outcome = self.handle_message(key, raw)  # raises ApiDown -> retry next cycle
                self.store.mark(key, outcome)
                if outcome not in ("no_images", "skipped"):
                    handled += 1
                    self.tag(imap, uid, outcome)
        finally:
            try:
                imap.logout()
            except Exception:
                pass
        return handled

    def tag(self, imap, uid, outcome: str) -> None:
        try:
            if self.cfg.b("MAIL_LABEL_RESULTS"):
                if self.cfg.is_gmail:
                    imap.uid("STORE", uid, "+X-GM-LABELS", f'("StegoShield/{outcome}")')
                else:
                    imap.uid("STORE", uid, "+FLAGS", f"(StegoShield_{outcome})")
            if self.cfg.b("MAIL_MARK_SEEN"):
                imap.uid("STORE", uid, "+FLAGS", r"(\Seen)")
        except Exception as e:  # labelling is cosmetic
            log.warning("could not label message: %s", e)

    # ---- one email
    def handle_message(self, key: str, raw: bytes) -> str:
        msg = email.message_from_bytes(raw, policy=email.policy.default)
        if msg.get(ALERT_HEADER):
            return "skipped"  # our own alert mail
        sender = parseaddr(str(msg.get("From", "")))[1].lower()
        subject = str(msg.get("Subject", ""))[:200]
        only = [s.lower() for s in self.cfg.lst("MAIL_ONLY_FROM")]
        if only and sender not in only:
            return "skipped"
        images = list(image_parts(msg))
        if not images:
            return "no_images"
        log.info("email from %s (%d image(s)): %s", sender, len(images), subject)
        results = [self.check_image(key, sender, subject, *img) for img in images]
        overall = max((r["verdict"] for r in results), key=lambda v: SEVERITY.get(v, 1))
        if overall in self.cfg.lst("ALERT_ON"):
            self.send_alert(msg, sender, subject, overall, results)
        if self.cfg.b("REPLY_TO_SENDER") and overall in ("STEGO_DETECTED", "UNCERTAIN"):
            self.reply_to_sender(msg, sender, subject, results)
        return overall

    def check_image(self, key, sender, subject, name, ctype, data) -> dict:
        sha = hashlib.sha256(data).hexdigest()
        row = {
            "checked_at": datetime.now().isoformat(timespec="seconds"), "msg_key": key,
            "sender": sender, "subject": subject, "filename": name, "sha256": sha,
            "size": len(data), "verdict": "ERROR", "confidence": None, "triage": None,
            "payload_type": None, "attack": None, "uncertainty": None, "analysis_id": None,
            "report_path": None, "quarantine_path": None, "disarmed_path": None, "error": None,
        }
        extras = {"report": None, "disarmed": None}
        if len(data) > self.cfg.i("STEGO_MAX_MB") * 1024 * 1024:
            row["error"] = "larger than STEGO_MAX_MB"
        else:
            try:
                resp = self.api.analyze(name, data, ctype)
                row["verdict"] = str(resp.get("verdict", "ERROR"))
                row["confidence"] = resp.get("confidence")
                # app/threat/__init__.py + analyze.py: payload_found, content_type,
                # risk_level (high|medium|low), attack_techniques [{id, name, basis}]
                ta = resp.get("threat_analysis") or {}
                if ta.get("payload_found"):
                    row["triage"] = ta.get("risk_level")
                    row["payload_type"] = ta.get("content_type")
                    ids = [t.get("id") for t in ta.get("attack_techniques") or [] if isinstance(t, dict)]
                    row["attack"] = ",".join(i for i in ids if i) or None
                reasons = (resp.get("decision") or {}).get("uncertainty_reasons")
                if reasons:
                    row["uncertainty"] = json.dumps(reasons)[:500]
                aid = resp.get("analysis_id")
                row["analysis_id"] = aid if isinstance(aid, str) and aid.startswith("req_") else None
            except ApiDown:
                raise
            except urllib.error.HTTPError as e:
                why = {400: "invalid or corrupt image", 413: "too large",
                       415: "format not supported (StegoShield takes PNG, JPEG, BMP, PGM/PPM)"}
                row["error"] = f"API HTTP {e.code}: {why.get(e.code, 'rejected')}"
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {e}"[:300]

        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        stem = f"{stamp}_{sha[:12]}_{name}"
        if row["verdict"] in ("STEGO_DETECTED", "UNCERTAIN"):
            try:
                rep = self.api.report_html(row["analysis_id"], name, data, ctype)
                p = self.cfg.data_dir / "reports" / f"{stem}.html"
                p.write_bytes(rep)
                row["report_path"], extras["report"] = str(p), (p.name, rep)
            except ApiDown:
                raise
            except Exception as e:
                log.warning("report failed for %s: %s", name, e)
        if row["verdict"] == "STEGO_DETECTED":
            q = self.cfg.data_dir / "quarantine" / f"{stem}.quarantined"
            q.write_bytes(data)  # renamed so it is not opened by accident
            row["quarantine_path"] = str(q)
            try:
                clean, _ = self.api.disarm(name, data, ctype)
                d = self.cfg.data_dir / "disarmed" / f"{stem}.disarmed.png"
                d.write_bytes(clean)
                row["disarmed_path"], extras["disarmed"] = str(d), (d.name, clean)
            except ApiDown:
                raise
            except Exception as e:
                log.warning("disarm failed for %s: %s", name, e)

        self.store.add_result(row)
        log.info("  %s -> %s (confidence %s, triage %s)%s", name, row["verdict"],
                 row["confidence"], row["triage"], f" error={row['error']}" if row["error"] else "")
        return {**row, **extras}

    # ---- outgoing mail
    def _send(self, m: EmailMessage) -> None:
        host, port = self.cfg.s("SMTP_HOST"), self.cfg.i("SMTP_PORT")
        user, pw = self.cfg.s("MAIL_USER"), self.cfg.s("MAIL_APP_PASSWORD")
        if port == 465:
            with smtplib.SMTP_SSL(host, port, context=ssl.create_default_context(), timeout=60) as s:
                s.login(user, pw)
                s.send_message(m)
        else:
            with smtplib.SMTP(host, port, timeout=60) as s:
                s.starttls(context=ssl.create_default_context())
                s.login(user, pw)
                s.send_message(m)

    def send_alert(self, msg, sender, subject, overall, results) -> None:
        to = self.cfg.s("ALERT_TO") or self.cfg.s("MAIL_USER")
        m = EmailMessage()
        m["From"], m["To"] = self.cfg.s("MAIL_USER"), to
        m["Subject"] = f"[StegoShield] {overall}: image(s) from {sender}"
        m[ALERT_HEADER] = "1"
        lines = [
            "StegoShield checked the images in an incoming email automatically.",
            "",
            f"From:     {sender}",
            f"Subject:  {subject}",
            f"Received: {msg.get('Date', '')}",
            f"Overall:  {overall}",
            "",
        ]
        for r in results:
            lines.append(f"- {r['filename']}  ({r['size']} bytes, sha256 {r['sha256'][:16]}...)")
            lines.append(f"    verdict {r['verdict']}, confidence {r['confidence']}")
            if r["triage"] or r["payload_type"]:
                lines.append(f"    hidden payload: type {r['payload_type']}, risk {r['triage']}")
            if r["attack"]:
                lines.append(f"    ATT&CK: {r['attack']}")
            if r["uncertainty"]:
                lines.append(f"    why uncertain: {r['uncertainty']}")
            if r["error"]:
                lines.append(f"    error: {r['error']}")
            if r["quarantine_path"]:
                lines.append(f"    original quarantined at {r['quarantine_path']}")
        lines += ["", "Payload text is never included. Do not open the original attachment;",
                  "use the disarmed copy if you need the picture."]
        m.set_content("\n".join(lines))
        for r in results:
            if self.cfg.b("ALERT_ATTACH_REPORT") and r["report"]:
                m.add_attachment(r["report"][1], maintype="text", subtype="html", filename=r["report"][0])
            if self.cfg.b("ALERT_ATTACH_DISARMED") and r["disarmed"]:
                m.add_attachment(r["disarmed"][1], maintype="image", subtype="png", filename=r["disarmed"][0])
        try:
            self._send(m)
            log.info("  alert sent to %s", to)
        except Exception as e:
            log.error("  alert email failed: %s", e)

    def reply_to_sender(self, msg, sender, subject, results) -> None:
        m = EmailMessage()
        m["From"], m["To"] = self.cfg.s("MAIL_USER"), sender
        m["Subject"] = subject if subject.lower().startswith("re:") else f"Re: {subject}"
        if msg.get("Message-ID"):
            m["In-Reply-To"] = m["References"] = msg["Message-ID"]
        m["Message-ID"] = make_msgid()
        m[ALERT_HEADER] = "1"
        flagged = ", ".join(r["filename"] for r in results if r["verdict"] != "CLEAN")
        m.set_content(
            "This is an automatic message. The image(s) you sent "
            f"({flagged}) were held for review by an automated steganalysis check.\n"
        )
        try:
            self._send(m)
        except Exception as e:
            log.error("  reply to sender failed: %s", e)


# --------------------------------------------------------------------------- main
def setup_logging(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.handlers.RotatingFileHandler(data_dir / "watcher.log", maxBytes=2_000_000,
                                              backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    log.setLevel(logging.INFO)


def main() -> int:
    ap = argparse.ArgumentParser(description="Scan email image attachments with StegoShield.")
    ap.add_argument("--env", default=str(BASE_DIR / "watcher.env"), help="config file")
    ap.add_argument("--once", action="store_true", help="one mailbox pass, then exit")
    ap.add_argument("--check", action="store_true", help="test API + IMAP + SMTP login, then exit")
    ap.add_argument("--test-image", metavar="PATH", help="analyse one local image, then exit")
    args = ap.parse_args()

    cfg = Config(Path(args.env))
    if not cfg.s("STEGOSHIELD_API_TOKEN"):
        ap.error("Set STEGOSHIELD_API_TOKEN to the scanner account's username:password.")
    setup_logging(cfg.data_dir)
    w = Watcher(cfg)

    if args.test_image:
        p = Path(args.test_image)
        ctype = mimetypes.guess_type(p.name)[0] or "image/png"
        r = w.check_image("local-test", "local", "local test", safe_name(p.name), ctype, p.read_bytes())
        print(json.dumps({k: v for k, v in r.items() if k not in ("report", "disarmed")}, indent=2))
        return 0

    if args.check:
        ok = True
        try:
            h = w.api.health()
            print("API      OK  ", cfg.s("STEGO_API_URL"), "| policy:", find_key(h, ["name"]))
        except Exception as e:
            ok = False
            print("API      FAIL", e)
        try:
            w.connect().logout()
            print("IMAP     OK  ", cfg.s("MAIL_IMAP_HOST"))
        except Exception as e:
            ok = False
            print("IMAP     FAIL", e)
        try:
            host, port = cfg.s("SMTP_HOST"), cfg.i("SMTP_PORT")
            s = smtplib.SMTP_SSL(host, port, context=ssl.create_default_context(), timeout=30) if port == 465 else smtplib.SMTP(host, port, timeout=30)
            if port != 465:
                s.starttls(context=ssl.create_default_context())
            s.login(cfg.s("MAIL_USER"), cfg.s("MAIL_APP_PASSWORD"))
            s.quit()
            print("SMTP     OK  ", host)
        except Exception as e:
            ok = False
            print("SMTP     FAIL", e)
        return 0 if ok else 1

    if not cfg.s("MAIL_USER") or not cfg.s("MAIL_APP_PASSWORD"):
        log.error("MAIL_USER / MAIL_APP_PASSWORD missing in %s", args.env)
        return 2

    log.info("watching %s/%s every %ss -> %s", cfg.s("MAIL_USER"), cfg.s("MAIL_FOLDER"),
             cfg.s("POLL_SECONDS"), cfg.s("STEGO_API_URL"))
    delay = cfg.i("POLL_SECONDS")
    while True:
        try:
            if cfg.b("STEGO_DASHBOARD_CONTROL") and w.api.dashboard_paused():
                log.info("Mailbox watcher paused by operator")
                n = 0
            else:
                n = w.run_cycle()
            if n:
                log.info("cycle done: %d email(s) with images checked", n)
            delay = cfg.i("POLL_SECONDS")
        except ApiDown as e:
            delay = min(max(delay * 2, 30), 900)
            log.warning("StegoShield API not reachable (%s); retrying in %ss", e, delay)
        except (imaplib.IMAP4.error, OSError) as e:
            delay = min(max(delay * 2, 30), 900)
            log.warning("mail error (%s); retrying in %ss", e, delay)
        except KeyboardInterrupt:
            return 0
        if args.once:
            return 0
        try:
            time.sleep(delay)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    sys.exit(main())
