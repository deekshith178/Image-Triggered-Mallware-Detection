"""Single-host encrypted storage for Firebase reports and optional Gmail grants."""
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3
import time


class Vault:
    def __init__(self, project, root=None):
        from cryptography.fernet import Fernet
        directory = Path(root or Path.home() / ".stegoshield") / project
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        key = directory / "private.key"
        self.path = directory / "private.sqlite3"
        if not key.exists() and not self.path.exists():
            with os.fdopen(os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                stream.write(Fernet.generate_key())
        self.cipher = Fernet(key.read_bytes())
        self.run("CREATE TABLE IF NOT EXISTS records (owner TEXT, id TEXT, expiry REAL, data BLOB, PRIMARY KEY(owner,id))")
        self.purge()

    def run(self, sql, args=()):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            return db.execute(sql, args).fetchall()

    def save(self, owner, key, data, expiry=0):
        raw = json.dumps([owner, key, data], allow_nan=False).encode()
        self.run("INSERT OR REPLACE INTO records VALUES (?,?,?,?)",
                 (owner, key, expiry, self.cipher.encrypt(raw)))

    def read(self, owner, key):
        rows = self.run("SELECT data FROM records WHERE owner=? AND id=? AND (expiry=0 OR expiry>?)",
                        (owner, key, time.time()))
        if rows:
            user, name, data = json.loads(self.cipher.decrypt(rows[0][0]))
            if (user, name) != (owner, key):
                raise ValueError("Record mismatch")
            return data

    def remove(self, owner, key=None):
        if key is None:
            self.run("DELETE FROM records WHERE owner=?", (owner,))
        else:
            self.run("DELETE FROM records WHERE owner=? AND id=?", (owner, key))

    def purge(self):
        self.run("DELETE FROM records WHERE expiry>0 AND expiry<=?", (time.time(),))

    def connected(self):
        return [row[0] for row in self.run("SELECT owner FROM records WHERE id='gmail'")]
