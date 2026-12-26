"""
Check the image attachments of incoming email with the StegoShield REST API.

  .venv/Scripts/python tools/email_scanner.py --once              # check unread mail, then exit
  .venv/Scripts/python tools/email_scanner.py --watch             # keep checking every 60 s
  .venv/Scripts/python tools/email_scanner.py --once --dry_run    # list what would be checked

Settings come from environment variables, so no password is ever stored in a file or on the command line:
  STEGOSHIELD_MAIL_HOST      IMAP server, e.g. imap.gmail.com (required)
  STEGOSHIELD_MAIL_USER      mailbox login (required)
  STEGOSHIELD_MAIL_PASSWORD  app password for that mailbox (required)
  STEGOSHIELD_MAIL_FOLDER    folder to watch (default INBOX)
  STEGOSHIELD_URL            API address (default http://127.0.0.1:8765)
  STEGOSHIELD_NTFY_URL       optional ntfy topic URL for phone/desktop push alerts

Use a dedicated mailbox: every unread message in the folder is read. Only image attachments are looked at
(PNG, BMP, JPEG, identified by their first bytes, not by the name); text, links and other files are ignored.
Attachments are held in memory only, never written to disk and never opened by anything but the API.
Each image goes to POST /analyze. STEGO DETECTED, UNCERTAIN and "could not be checked" raise an alert;
NO STEGO DETECTED does not (it is not proof the image is safe). Alerts: console, a Windows balloon
notification on Windows, and ntfy when configured. Results (hashes and verdicts, never payload text) are
appended to logs/email_scan_results.jsonl. Messages are marked read once checked and remembered in
logs/email_scanner_state.json so none is checked twice.
"""

from __future__ import annotations

import argparse
import email
import hashlib
import imaplib
import ssl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from email import policy
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
RESULTS_LOG = ROOT / "logs" / "email_scan_results.jsonl"
STATE_FILE = ROOT / "logs" / "email_scanner_state.json"
MAX_IMAGE_BYTES = 20 * 1024 * 1024   # same cap as the API
MAX_IMAGES_PER_MAIL = 10
ALERT_VERDICTS = {"STEGO_DETECTED", "UNCERTAIN", "ERROR"}
TITLES = {"STEGO_DETECTED": "Hidden data detected", "UNCERTAIN": "Image inconclusive",
          "CLEAN": "Image clean", "ERROR": "Image could not be checked"}


def image_kind(data: bytes) -> str | None:
    """PNG, JPEG or BMP from the first bytes. The API decodes and validates again."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"BM"):
        return "bmp"
    return None


def image_attachments(msg) -> list[tuple[str, bytes]]:
    """(file name, bytes) of every image part, at most MAX_IMAGES_PER_MAIL, each within the size cap."""
    found = []
    for part in msg.walk():
        if part.is_multipart():
            continue
        disposition = part.get_content_disposition()
        maintype = part.get_content_maintype()
        if maintype != "image" and not (disposition == "attachment" and (part.get_filename() or "").lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))):
            continue
        data = part.get_payload(decode=True) or b""
        if not image_kind(data):
            continue
        if len(data) > MAX_IMAGE_BYTES:
            found.append((part.get_filename() or "image", b""))  # reported as too large, not sent
            continue
        found.append((part.get_filename() or f"image.{image_kind(data)}", data))
        if len(found) >= MAX_IMAGES_PER_MAIL:
            break
    return found


def analyse(client: httpx.Client, base_url: str, name: str, data: bytes) -> dict:
    """One /analyze call. Never raises: a failure comes back as verdict ERROR with a short reason."""
    if not data:
        return {"verdict": "ERROR", "error": "image is larger than 20 MB"}
    token = os.environ.get("STEGOSHIELD_API_TOKEN", "")
    headers = {}
    if token:
        url = httpx.URL(base_url)
        if url.scheme != "https" and url.host not in ("127.0.0.1", "::1", "localhost"):
            return {"verdict": "ERROR", "error": "API token requires HTTPS outside loopback"}
        headers["Authorization"] = "Bearer " + token
    try:
        reply = client.post(f"{base_url}/analyze", headers=headers, files={"file": (Path(name).name or "image", data)}, timeout=120)
    except httpx.HTTPError as exc:
        return {"verdict": "ERROR", "error": f"could not reach StegoShield: {type(exc).__name__}"}
    try:
        body = reply.json()
    except ValueError:
        body = {}
    if reply.status_code != 200 or "verdict" not in body:
        detail = body.get("detail") if isinstance(body, dict) else None
        return {"verdict": "ERROR", "error": str(detail or f"HTTP {reply.status_code}")[:200]}
    return body


def describe(result: dict, sender: str, subject: str, name: str) -> tuple[str, str, int]:
    """(title, message, ntfy priority) for one result."""
    verdict = result.get("verdict", "ERROR")
    lines = [f"File: {name}", f"From: {sender}", f"Subject: {subject}"]
    label = (result.get("assessment") or {}).get("verdict_label")
    if label:
        lines.append(f"Result: {label}")
    if isinstance(result.get("confidence"), (int, float)):
        lines.append(f"Combined score: {result['confidence']:.2f}")
    why = [r.get("title", "") for r in (result.get("decision") or {}).get("reasons", []) if r.get("blocking")]
    if why:
        lines.append("Why: " + "; ".join(why))
    if verdict == "ERROR":
        lines.append(f"Error: {result.get('error', 'no answer')}")
    if verdict == "CLEAN":
        lines.append("A clean result does not prove the image is safe.")
    priority = {"STEGO_DETECTED": 5, "UNCERTAIN": 3, "CLEAN": 1}.get(verdict, 3)
    return TITLES.get(verdict, TITLES["ERROR"]), "\n".join(lines), priority


def notify(title: str, message: str, priority: int, ntfy_url: str | None, client: httpx.Client) -> None:
    print(f"\n*** {title} ***\n{message}\n", flush=True)
    if sys.platform == "win32":
        # Pass untrusted mail text as data without adding it to the PowerShell command line.
        script = ("Add-Type -AssemblyName System.Windows.Forms,System.Drawing;"
                  "$n=New-Object System.Windows.Forms.NotifyIcon;$n.Icon=[System.Drawing.SystemIcons]::Warning;"
                  "$n.Visible=$true;$n.ShowBalloonTip(10000,$env:STEGOSHIELD_ALERT_TITLE,$env:STEGOSHIELD_ALERT_MESSAGE,"
                  "[System.Windows.Forms.ToolTipIcon]::Warning);"
                  "Start-Sleep -Seconds 11;$n.Dispose()")
        try:
            env = {**os.environ, "STEGOSHIELD_ALERT_TITLE": title,
                   "STEGOSHIELD_ALERT_MESSAGE": message.replace("\n", " | ")}
            subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                             env=env, creationflags=subprocess.CREATE_NO_WINDOW,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass
    if ntfy_url:
        try:
            client.post(ntfy_url, content=message.encode("utf-8"),
                        headers={"Title": title, "Priority": str(priority)}, timeout=15).raise_for_status()
        except httpx.HTTPError as exc:
            print(f"ntfy failed: {type(exc).__name__}", file=sys.stderr)


def load_state() -> set[str]:
    try:
        return set(json.loads(STATE_FILE.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return set()


def save_state(done: set[str]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(sorted(done)[-5000:]), encoding="utf-8")


def log_result(row: dict) -> None:
    RESULTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def scan_once(imap, client: httpx.Client, base_url: str, ntfy_url: str | None = None, dry_run: bool = False,
              state: set[str] | None = None) -> int:
    """Check every unread message once. Returns the number of images checked."""
    state = load_state() if state is None else state
    status, data = imap.search(None, "UNSEEN")
    if status != "OK":
        raise RuntimeError("mailbox search failed")
    checked = 0
    for num in data[0].split():
        status, fetched = imap.fetch(num, "(BODY.PEEK[])")   # PEEK: stays unread until we are done
        if status != "OK" or not fetched or not isinstance(fetched[0], tuple):
            continue
        msg = email.message_from_bytes(fetched[0][1], policy=policy.default)
        key = str(msg.get("Message-ID") or hashlib.sha256(fetched[0][1]).hexdigest())
        if key in state:
            if dry_run:
                continue
            imap.store(num, "+FLAGS", "\\Seen")
            continue
        sender, subject = str(msg.get("From", "unknown")), str(msg.get("Subject", ""))
        images = image_attachments(msg)
        for name, blob in images:
            if dry_run:
                print(f"would check: {name} ({len(blob)} bytes) from {sender}")
                continue
            result = analyse(client, base_url, name, blob)
            verdict = result.get("verdict", "ERROR")
            checked += 1
            log_result({"time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "from": sender,
                        "subject": subject, "file": name, "sha256": hashlib.sha256(blob).hexdigest() if blob else None,
                        "verdict": verdict, "score": result.get("confidence"), "analysis_id": result.get("analysis_id"),
                        "error": result.get("error")})
            if verdict in ALERT_VERDICTS:
                notify(*describe(result, sender, subject, name), ntfy_url, client)
            else:
                print(f"clean: {name} from {sender} (score {result.get('confidence')})", flush=True)
        if not dry_run:
            state.add(key)
            save_state(state)
            imap.store(num, "+FLAGS", "\\Seen")
    return checked


def connect(host: str, user: str, password: str, folder: str):
    imap = imaplib.IMAP4_SSL(host, ssl_context=ssl.create_default_context(), timeout=30)
    imap.login(user, password)
    status, _ = imap.select(folder)
    if status != "OK":
        raise RuntimeError(f"cannot open folder {folder!r}")
    return imap


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true", help="check unread mail once, then exit")
    mode.add_argument("--watch", action="store_true", help="keep checking")
    ap.add_argument("--interval", type=int, default=60, help="seconds between checks with --watch (default 60)")
    ap.add_argument("--dry_run", action="store_true", help="list images, send nothing, mark nothing read")
    args = ap.parse_args(argv)

    env = os.environ
    missing = [k for k in ("STEGOSHIELD_MAIL_HOST", "STEGOSHIELD_MAIL_USER", "STEGOSHIELD_MAIL_PASSWORD") if not env.get(k)]
    if not args.dry_run and not env.get("STEGOSHIELD_API_TOKEN"):
        missing.append("STEGOSHIELD_API_TOKEN")
    if missing:
        print("Set these environment variables first: " + ", ".join(missing), file=sys.stderr)
        return 2
    base_url = env.get("STEGOSHIELD_URL", "http://127.0.0.1:8765").rstrip("/")
    ntfy_url = env.get("STEGOSHIELD_NTFY_URL") or None
    url = httpx.URL(base_url)
    if not args.dry_run and url.scheme != "https" and url.host not in ("127.0.0.1", "::1", "localhost"):
        print("Use HTTPS for the remote scanner API.", file=sys.stderr)
        return 2
    with httpx.Client() as client:
        try:
            client.get(f"{base_url}/health", timeout=10).raise_for_status()
            if not args.dry_run:
                client.get(f"{base_url}/auth/me", timeout=10, headers={
                    "Authorization": "Bearer " + env["STEGOSHIELD_API_TOKEN"]}).raise_for_status()
        except httpx.HTTPError as exc:
            print(f"StegoShield is not answering at {base_url} ({type(exc).__name__}). Start it first.", file=sys.stderr)
            return 3
        while True:
            try:
                imap = connect(env["STEGOSHIELD_MAIL_HOST"], env["STEGOSHIELD_MAIL_USER"], env["STEGOSHIELD_MAIL_PASSWORD"],
                               env.get("STEGOSHIELD_MAIL_FOLDER", "INBOX"))
                try:
                    n = scan_once(imap, client, base_url, ntfy_url, args.dry_run)
                    print(f"{datetime.now():%H:%M:%S} checked {n} image(s)", flush=True)
                finally:
                    try:
                        imap.logout()
                    except Exception:
                        pass
            except (imaplib.IMAP4.error, OSError, RuntimeError) as exc:
                print(f"mail error: {type(exc).__name__}: {exc}", file=sys.stderr)
                if args.once:
                    return 1
            if args.once:
                return 0
            time.sleep(max(10, args.interval))


if __name__ == "__main__":
    sys.exit(main())
