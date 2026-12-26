"""Run only under the demo Firebase emulators. No live account or project is used."""
import os
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

PROJECT = "demo-stegoshield"
AUTH = "127.0.0.1:9099"
STORE = "127.0.0.1:8080"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_environment():
    for key, expected in (("FIREBASE_AUTH_EMULATOR_HOST", AUTH),
                          ("FIRESTORE_EMULATOR_HOST", STORE),
                          ("GCLOUD_PROJECT", PROJECT)):
        require(os.getenv(key) == expected, f"Expected local {key}={expected}")
    require(not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"), "Remove live credentials from this test environment")


def main():
    check_environment()
    import firebase_admin
    from firebase_admin import auth
    from google.auth.credentials import AnonymousCredentials
    from google.cloud.firestore import Client
    from app.cloud import Firebase
    from app.private_store import Vault

    instance = firebase_admin.initialize_app(options={"projectId": PROJECT}, name="isolation")
    db = Client(project=PROJECT, credentials=AnonymousCredentials())
    service = Firebase(PROJECT, "", auth, instance, db)
    with TemporaryDirectory() as folder, httpx.Client(trust_env=False, timeout=10) as client:
        service.vault = Vault(PROJECT, Path(folder))

        def account(label):
            password = secrets.token_urlsafe(24)
            email = f"{label}-{secrets.token_hex(6)}@example.com"
            user = auth.create_user(email=email, password=password, email_verified=True, app=instance)
            response = client.post(
                f"http://{AUTH}/identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=demo",
                json={"email": email, "password": password, "returnSecureToken": True})
            require(response.status_code == 200, "Emulator sign-in failed")
            header = "Bearer " + response.json()["idToken"]
            owner = service.identify(header)
            require(owner, "Verified identity rejected")
            service.profile(owner, {"display_name": label, "theme": "dark"}, True)
            return owner, user.uid, header

        first, uid, token = account("first")
        second, other_uid, other_token = account("second")
        require(first != second, "Accounts share a namespace")
        now = datetime.now(timezone.utc)
        result = {"analysis_id": "sample", "analysed_at_utc": now.isoformat(),
                  "verdict": "UNCERTAIN", "input": {"detected_format": "PNG"},
                  "report": {"expires_at_utc": (now + timedelta(days=1)).isoformat()},
                  "source": "gmail"}
        service.record(first, result)
        service.vault.save(first, "sample", {"report": "first"})
        require(not service.history(second), "Foreign history visible")
        require(service.vault.read(second, "sample") is None, "Foreign report visible")
        service.delete(second, "sample")
        require(len(service.history(first)) == 1, "Cross-account delete affected first user")
        url = f"http://{STORE}/v1/projects/{PROJECT}/databases/(default)/documents/scannerUsers/{first}"
        for headers in ({}, {"Authorization": token}, {"Authorization": other_token}):
            for path in (url, url + "/scans/sample"):
                require(client.get(path, headers=headers).status_code == 403, "Direct Firestore read allowed")
                require(client.patch(path, headers=headers, json={"fields": {}}).status_code == 403,
                        "Direct Firestore write allowed")
        service.scans(first).document("sample").update({"deleteAt": now - timedelta(seconds=1)})
        require(not service.history(first), "Expired history visible")
        service.record(second, result)
        service.erase(first, uid)
        require(not service.identify(token), "Deleted identity accepted")
        require(not db.collection("scannerUsers").document(first).get().exists, "Profile retained")
        require(not service.scans(first).document("sample").get().exists, "Scan retained")
        require(service.vault.read(first, "sample") is None, "Report retained")
        require(len(service.history(second)) == 1, "Account erase affected other user")
        service.erase(second, other_uid)
    db.close()
    firebase_admin.delete_app(instance)
    print("PASS: two accounts, direct access denied, history expiry, deletion and isolation")


if __name__ == "__main__":
    main()
