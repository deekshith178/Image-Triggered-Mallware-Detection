"""Launch the loopback dashboard or verify the local installation without cloud access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ADDRESS = "http://127.0.0.1:8000"


def configure():
    os.chdir(ROOT)
    for key in ("DATABASE_URL", "REDIS_URL", "FIREBASE_PROJECT", "FIREBASE_WEB_KEY"):
        os.environ.pop("STEGOSHIELD_" + key, None)
    os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "stego-mpl")
    filename = ROOT / ".env.dashboard-local.txt"
    if not filename.is_file():
        raise SystemExit("Local review credentials missing. Follow docs/access.md for a new installation.")
    raw = filename.read_text(encoding="utf-8-sig")
    def field(key):
        match = re.search(r"(?im)^" + key + r"[ \t]*[:=][ \t]*(.+)$", raw)
        if not match or not match[1].strip():
            raise SystemExit("Missing local " + key)
        return match[1].strip()
    user, password = field("Username"), field("Password")
    os.environ["STEGOSHIELD_KEY_HASHES"] = json.dumps({user: hashlib.sha256(password.encode()).hexdigest()})
    os.environ["STEGOSHIELD_MAIL_OPERATOR"] = user


def gmail_check():
    """Interactive connection check only. Never select a folder or send a message."""
    import getpass
    import imaplib
    import smtplib
    import ssl
    if not sys.stdin.isatty():
        raise SystemExit("Run this check from an interactive terminal.")
    address = input("Dedicated Gmail test address: ").strip()
    if not re.fullmatch(r"[^@\s]+@gmail\.com", address, re.I):
        raise SystemExit("Expected a Gmail test address.")
    secret = getpass.getpass("Gmail app password (hidden): ").replace(" ", "")
    if not secret:
        raise SystemExit("No password entered.")
    context = ssl.create_default_context()
    stage = "IMAP"
    try:
        with imaplib.IMAP4_SSL("imap.gmail.com", 993, ssl_context=context, timeout=30) as inbox:
            inbox.login(address, secret)
        print("PASS IMAP login")
        stage = "SMTP"
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=context, timeout=30) as outbox:
            outbox.login(address, secret)
        print("PASS SMTP login. No messages read or sent.")
    except (OSError, imaplib.IMAP4.error, smtplib.SMTPException):
        print("FAIL", stage, "Check network access and app password.")
        return 1
    return 0


def verify():
    import httpx
    results = {}
    (ROOT / "reports").mkdir(exist_ok=True)
    try:
        with httpx.Client(base_url=ADDRESS, trust_env=False, timeout=45) as client:
            results["dashboard"] = "workspace.js" in client.get("/", headers={"Accept":"text/html"}).text
            results["ready"] = client.get("/ready").status_code == 200
            results["private_controls"] = client.get("/mail/control").status_code == 401
    except httpx.HTTPError:
        results["dashboard"] = False
        print("Start the dashboard with review.bat before running verification.")
    checks = {
        "offline_inbox": [sys.executable, "tools/check_gmail_automation.py"],
        "application": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "--basetemp=.venv/review_" + str(os.getpid()), "--tb=short",
                        "tests/test_mail_watcher.py", "tests/test_email_scanner.py", "tests/test_email_workflow.py",
                        "tests/test_access_control.py", "tests/test_cloud_accounts.py", "tests/test_personal.py", "tests/test_reports.py",
                        "tests/test_api.py", "tests/test_dashboard_view.py"],
        "browser_logic": ["node", "--test", "tests/web_share.test.cjs", "tests/workspace.test.cjs",
                          "tests/firebase_auth.test.cjs", "tests/personal.test.cjs"]
    }
    for name, command in checks.items():
        try:
            results[name] = subprocess.run(command, timeout=600).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            results[name] = False
    output = ROOT / "reports/local-review.json"
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for name, passed in results.items():
        print("PASS" if passed else "FAIL", name)
    print("Local checks only. Live mail, cloud services and release checks are separate.")
    return int(not all(results.values()))


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--gmail-check", action="store_true")
    args = parser.parse_args()
    if args.gmail_check:
        return gmail_check()
    configure()
    if args.verify:
        return verify()
    import uvicorn
    print("Local review at", ADDRESS, "Keep this window open. No mailbox is connected.", flush=True)
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, proxy_headers=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
