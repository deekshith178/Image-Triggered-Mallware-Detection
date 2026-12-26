"""Optional Firebase identity and private history. No cloud calls in local mode."""
import hashlib
import os
import re
import unicodedata
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator
from datetime import datetime, timedelta, timezone


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    display_name: str = Field(min_length=1, max_length=60)
    theme: Literal["light", "dark"]

    @field_validator("display_name")
    @classmethod
    def clean_name(cls, value):
        if any(unicodedata.category(c) in ("Cc", "Cs") for c in value):
            raise ValueError("Enter a single line of text")
        return value


def configured():
    project = os.getenv("STEGOSHIELD_FIREBASE_PROJECT", "").strip()
    key = os.getenv("STEGOSHIELD_FIREBASE_WEB_KEY", "").strip()
    if not (project or key):
        return None
    if not re.fullmatch(r"[a-z][a-z0-9-]{4,28}[a-z0-9]", project) or not re.fullmatch(r"[\w-]{20,100}", key):
        raise ValueError("Configure both the Firebase project ID and public Web API key.")
    if os.getenv("FIREBASE_AUTH_EMULATOR_HOST") or os.getenv("FIRESTORE_EMULATOR_HOST"):
        raise ValueError("Do not mix emulator credentials and live Firebase configuration.")
    import firebase_admin
    from firebase_admin import auth, firestore
    instance = firebase_admin.initialize_app(options={"projectId": project, "httpTimeout": 10},
                                             name="stegoshield")
    from app.private_store import Vault
    provider = Firebase(project, key, auth, instance, firestore.client(app=instance))
    provider.vault = Vault(project)
    return provider


class Firebase:
    def __init__(self, project, key, auth, instance, db):
        self.project, self.key = project, key
        self.auth, self.instance, self.db = auth, instance, db

    vault = None

    def identify(self, header, context=None):
        scheme, _, token = header.partition(" ")
        if scheme.lower() != "bearer" or not token or len(token) > 8192 or token.count(".") != 2:
            return None
        try:
            claims = self.auth.verify_id_token(token, app=self.instance, check_revoked=True)
        except (ValueError, self.auth.InvalidIdTokenError, self.auth.UserDisabledError,
                self.auth.UserNotFoundError, self.auth.RevokedIdTokenError):
            return None
        uid = claims.get("uid")
        if not isinstance(uid, str) or not uid or claims.get("email_verified") is not True:
            return None
        if context is not None:
            context["identity"] = {k: claims.get(k) for k in ("uid", "email", "auth_time")}
        # A distinct namespace avoids collisions with legacy account names.
        return "fb." + hashlib.sha256((self.project + "/" + uid).encode()).hexdigest()[:40]

    def scans(self, owner):
        return self.db.collection("scannerUsers").document(owner).collection("scans")

    def profile(self, owner, values, initialize):
        ref = self.db.collection("scannerUsers").document(owner)
        now = datetime.now(timezone.utc)
        if initialize:
            snapshot = ref.get(retry=None, timeout=5)
            if not snapshot.exists:
                try:
                    ref.create(dict(values, created_at=now, updated_at=now), retry=None, timeout=5)
                    return values
                except Exception as exc:
                    from google.api_core.exceptions import AlreadyExists
                    if not isinstance(exc, AlreadyExists):
                        raise
                    # Another tab completed the first sign-in.
                    snapshot = ref.get(retry=None, timeout=5)
            stored = snapshot.to_dict()
            return Profile(display_name=stored["display_name"], theme=stored["theme"]).model_dump()
        ref.update(dict(values, updated_at=now), retry=None, timeout=5)
        return values

    def record(self, owner, result):
        item = {
            "id": result["analysis_id"], "time": result["analysed_at_utc"],
            "verdict": result["verdict"], "format": result["input"].get("detected_format"),
            "expires": result["report"]["expires_at_utc"],
            "deleteAt": datetime.now(timezone.utc) + timedelta(days=30),
        }
        if result.get("source") == "gmail":
            item["source"] = "gmail"
        self.scans(owner).document(item["id"]).set(item, retry=None, timeout=5)

    def history(self, owner):
        now = datetime.now(timezone.utc)
        query = self.scans(owner).order_by("time", direction="DESCENDING").limit(100)
        rows = []
        for doc in query.stream(retry=None, timeout=5):
            item = doc.to_dict()
            if item["deleteAt"] > now:
                rows.append({key: item[key] for key in ("id", "time", "verdict", "format", "expires", "source") if key in item})
        return rows

    def erase(self, owner, uid):
        # Small batches permit retrying interrupted cleanup without loading a whole account.
        while True:
            docs = list(self.scans(owner).limit(200).stream(retry=None, timeout=10))
            if not docs:
                break
            batch = self.db.batch()
            for doc in docs:
                batch.delete(doc.reference)
            batch.commit(retry=None, timeout=10)
        self.db.collection("scannerUsers").document(owner).delete(retry=None, timeout=5)
        if self.vault:
            self.vault.remove(owner)
        self.auth.delete_user(uid, app=self.instance)

    def delete(self, owner, scan):
        if self.vault:
            self.vault.remove(owner, scan)
        self.scans(owner).document(scan).delete(retry=None, timeout=5)
