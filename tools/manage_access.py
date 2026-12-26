"""Manage local StegoShield API keys. Run from the project root and restart the API."""
import argparse
import json
import os
import secrets
from pathlib import Path

from app.access import KEY_FILE, USER, digest, read_keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["add", "rotate", "remove", "list"])
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if "STEGOSHIELD_KEY_HASHES" in os.environ:
        parser.error("Environment registry is active. Manage its digests in your deployment settings.")
    keys = read_keys()
    name = args.name
    if args.action == "list":
        print("\n".join(sorted(keys)))
        return
    if not name or not USER.fullmatch(name):
        parser.error("Use 1-48 letters, digits, hyphens or underscores for the account.")
    if (name in keys) == (args.action == "add"):
        parser.error("Account exists" if name in keys else "Unknown account")
    if args.action == "remove":
        del keys[name]
    else:
        secret = secrets.token_urlsafe(32)
        keys[name] = digest(secret)
    temp = Path(str(KEY_FILE) + "." + secrets.token_hex(8))
    try:
        with os.fdopen(os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as f:
            json.dump(keys, f)
        os.replace(temp, KEY_FILE)
    finally:
        temp.unlink(missing_ok=True)
    if args.action != "remove":
        print(f"Username: {name}\nPassword (shown once): {secret}")
    print("Restart StegoShield to apply the change.")


if __name__ == "__main__":
    main()
