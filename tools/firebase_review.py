"""Start an explicitly configured Firebase dashboard on loopback only."""
import argparse
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import re
from dotenv import dotenv_values, set_key

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / ".env.firebase-local.json"
ENV = ROOT / ".env"


def configure(path, web_key):
    credential = Path(path).expanduser().resolve()
    if credential.is_relative_to(ROOT):
        raise ValueError("Move the service account JSON outside the repository.")
    if not credential.is_file():
        raise ValueError("Service account file missing. Run firebase-review.bat --setup.")
    data = json.loads(credential.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("type") != "service_account" or not all(
        data.get(key) for key in ("client_email", "private_key", "project_id")
    ):
        raise ValueError("Expected a Firebase Admin service account JSON file.")
    project = data["project_id"]
    if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project):
        raise ValueError("Invalid project ID.")
    if not re.fullmatch(r"[A-Za-z0-9_-]{20,100}", web_key):
        raise ValueError("Enter just the Web app apiKey value without quotes.")
    for name in ("STEGOSHIELD_DATABASE_URL", "STEGOSHIELD_REDIS_URL", "STEGOSHIELD_KEY_HASHES",
                 "STEGOSHIELD_MAIL_OPERATOR"):
        os.environ.pop(name, None)
    os.environ.update(GOOGLE_APPLICATION_CREDENTIALS=str(credential),
                      STEGOSHIELD_FIREBASE_PROJECT=project, STEGOSHIELD_FIREBASE_WEB_KEY=web_key,
                      OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return {"credentials_path": str(credential), "web_key": web_key}


def setup(reset=False):
    values = dotenv_values(ENV, interpolate=False)
    for setting in ("STEGOSHIELD_GMAIL_CLIENT_ID","STEGOSHIELD_GMAIL_CLIENT_SECRET"):
        if values.get(setting):
            os.environ[setting]=values[setting]
    oauth_path = values.get("STEGOSHIELD_GMAIL_OAUTH_FILE")
    if oauth_path:
        os.environ["STEGOSHIELD_GMAIL_OAUTH_FILE"] = oauth_path
    path = values.get("GOOGLE_APPLICATION_CREDENTIALS")
    key = values.get("STEGOSHIELD_FIREBASE_WEB_KEY")
    project = values.get("STEGOSHIELD_FIREBASE_PROJECT")
    if not reset and (path or key or project):
        if not path or not key:
            raise ValueError("Incomplete Firebase .env. Run firebase-review.bat --setup.")
        configure(path, key)
        if project and project != os.environ["STEGOSHIELD_FIREBASE_PROJECT"]:
            raise ValueError("Project ID and service account do not match.")
        return
    if not reset and SETTINGS.is_file():
        saved = json.loads(SETTINGS.read_text(encoding="utf-8"))
        path, key = saved["credentials_path"], saved["web_key"]
    else:
        path = input("Full path to your service account JSON outside the repo: ").strip().strip('"')
        key = input("Firebase Web app apiKey: ").strip()
    configure(path, key)
    for name in ("STEGOSHIELD_FIREBASE_PROJECT", "STEGOSHIELD_FIREBASE_WEB_KEY", "GOOGLE_APPLICATION_CREDENTIALS"):
        value = os.environ[name]
        if name == "GOOGLE_APPLICATION_CREDENTIALS":
            value = Path(value).as_posix()
        set_key(str(ENV), name, value)


def already_running(project):
    connection = HTTPConnection("127.0.0.1", 8000, timeout=3)
    try:
        connection.request("GET", "/", headers={"Accept": "text/html"})
        response = connection.getresponse()
        if response.status == 200 and f'data-project="{project}"'.encode() in response.read(4096):
            return True
    except ConnectionRefusedError:
        return False
    except (OSError, HTTPException):
        pass
    finally:
        connection.close()
    raise SystemExit("Port 8000 is busy or unreachable. Check the listener before restarting Firebase review.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--gmail", action="store_true", help="Link a Google OAuth web client file")
    args = parser.parse_args()
    os.chdir(ROOT)
    setup(args.setup)
    if args.gmail:
        from app.gmail import web_client
        path = Path(input("Path to the Gmail OAuth Web client JSON outside the repository: ").strip().strip('"')).expanduser().resolve()
        web_client(path, os.environ["STEGOSHIELD_FIREBASE_PROJECT"])
        set_key(str(ENV), "STEGOSHIELD_GMAIL_OAUTH_FILE", path.as_posix())
        os.environ["STEGOSHIELD_GMAIL_OAUTH_FILE"] = str(path)
    if already_running(os.environ["STEGOSHIELD_FIREBASE_PROJECT"]):
        print("Firebase dashboard already running. Open http://127.0.0.1:8000/")
        if args.gmail or args.setup:
            print("Settings saved.")
        print("To apply changed settings, press Ctrl+C in the original server window, then run firebase-review.bat.")
        if os.environ.get("STEGOSHIELD_REVIEW_PAUSE") and os.isatty(0):
            input("Press Enter to close this window.")
        return
    from app.main import app
    if app.state.cloud is None:
        raise SystemExit("Firebase configuration is required.")
    print("Firebase project", app.state.cloud.project, flush=True)
    try:
        app.state.cloud.db.collection("scannerUsers").document("connection-check").get(retry=None, timeout=12)
    except Exception as exc:
        raise SystemExit(f"Firestore check failed ({type(exc).__name__}). Check the default database and service account access.") from None
    print("Firestore read check passed. Open http://localhost:8000/", flush=True)
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, proxy_headers=False)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as error:
        raise SystemExit(f"Setup failed. {error}") from None
