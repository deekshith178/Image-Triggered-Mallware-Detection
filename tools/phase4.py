"""Start local PostgreSQL and Redis with Compose, then run native API and worker processes."""
import argparse
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / ".env.phase4"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "up", "down", "api", "worker"))
    action = parser.parse_args().action
    os.chdir(ROOT)
    if action == "init":
        if ENV.exists():
            parser.error("Credentials already exist. Keep this file with its matching database volume.")
        with os.fdopen(os.open(ENV, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as handle:
            for name in ("STEGO_PG_PASSWORD", "STEGO_REDIS_PASSWORD"):
                print(name + "=" + secrets.token_urlsafe(32), file=handle)
        print("Created local service credentials in .env.phase4. Keep the file private.")
        return
    if not ENV.is_file():
        parser.error("Run python -m tools.phase4 init first")
    values = dict(line.split("=", 1) for line in ENV.read_text().splitlines() if line)
    for name in ("STEGO_PG_PASSWORD", "STEGO_REDIS_PASSWORD"):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{43}", values.get(name, "")):
            parser.error("Invalid local service credentials")
    if action in ("up", "down"):
        command = ["docker", "compose", "--env-file", str(ENV), "-f", "compose.phase4.yml"]
        command.extend(["up", "-d", "--wait"] if action == "up" else ["down"])
        try:
            sys.exit(subprocess.call(command, env={**os.environ, **values}))
        except FileNotFoundError:
            parser.error("Docker Compose is required for the local data services")
    os.environ["STEGOSHIELD_DATABASE_URL"] = (
        f"postgresql://stego:{values['STEGO_PG_PASSWORD']}@127.0.0.1:55432/stegoshield")
    os.environ["STEGOSHIELD_REDIS_URL"] = (
        f"redis://:{values['STEGO_REDIS_PASSWORD']}@127.0.0.1:56379/0")
    if action == "worker":
        import runpy
        runpy.run_module("app.worker", run_name="__main__")
    else:
        import uvicorn
        uvicorn.run("app.main:app", host="127.0.0.1", port=8000, proxy_headers=False)


if __name__ == "__main__":
    main()
