"""
Check that the files Git would commit contain no datasets, model weights, large binaries,
.env files or credential-like strings.

    python tools/check_repo_hygiene.py          # exit 1 and list problems if any

"Files Git would commit" = tracked files plus untracked files not excluded by .gitignore
(`git ls-files --cached --others --exclude-standard`), so the check works before the first
commit as well as in CI. A line ending in `hygiene: allow` is exempt from the secret scan.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

MAX_FILE_BYTES = 5 * 1024 * 1024
SCAN_LIMIT_BYTES = 2 * 1024 * 1024
WEIGHT_AND_ARCHIVE_SUFFIXES = (".pt", ".pth", ".ckpt", ".h5", ".onnx", ".pkl", ".bin",
                               ".npy", ".npz", ".zip", ".tar", ".gz", ".7z")
FORBIDDEN_PREFIXES = ("dataset/", "archive (1)/", "app/explain/output/", "data/processed/",
                      "logs/", ".venv/", ".venv-gpu/")
SECRET_PATTERNS = [
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----")),
    ("AWS access key ID", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b")),
    ("API secret key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{24,}")),
    ("hard-coded credential", re.compile(
        r"(?i)\b(?:password|passwd|secret|api_?key|access_token|auth_token)\s*[:=]\s*"
        r"['\"][^'\"\s]{8,}['\"]")),
]
ALLOW_MARK = "hygiene: allow"


def committable_files(root: str) -> list[str]:
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         cwd=root, capture_output=True, check=True).stdout
    return sorted({p for p in out.decode("utf-8").split("\0") if p})


def path_problems(rel: str) -> list[str]:
    norm = rel.replace("\\", "/")
    lower = norm.lower()
    name = os.path.basename(lower)
    problems = []
    if lower.startswith(FORBIDDEN_PREFIXES + (".audit_tmp_", ".runtime_tmp_", "jpeg dataset/",
                                            "downloads/", ".firebase/")):
        problems.append(f"{rel}: data/runtime output must not be committed")
    if (name in {"private.key", "firebase-admin.json", "watcher.env"}
            or name.startswith("private.sqlite3")
            or (name.endswith(".json") and ("firebase-adminsdk" in name
                or name.startswith(("client_secret", "service-account"))))):
        problems.append(f"{rel}: private credentials or account storage must not be committed")
    if lower.endswith(WEIGHT_AND_ARCHIVE_SUFFIXES):
        problems.append(f"{rel}: model weights / archives must not be committed")
    if (name == ".env" or name.startswith(".env.")) and name != ".env.example":
        problems.append(f"{rel}: environment files may hold secrets; commit .env.example only")
    return problems


def secret_problems(rel: str, text: str) -> list[str]:
    problems = []
    for lineno, line in enumerate(text.splitlines(), 1):
        if ALLOW_MARK in line:
            continue
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(line):
                problems.append(f"{rel}:{lineno}: possible {label}")
    return problems


def check(root: str) -> list[str]:
    problems = []
    for rel in committable_files(root):
        problems += path_problems(rel)
        path = os.path.join(root, rel)
        try:
            size = os.path.getsize(path)
        except OSError:
            continue  # tracked but deleted in the working tree
        if size > MAX_FILE_BYTES:
            problems.append(f"{rel}: {size / 1e6:.1f} MB is over the {MAX_FILE_BYTES // 2**20} MB limit")
            continue
        with open(path, "rb") as fh:
            head = fh.read(SCAN_LIMIT_BYTES)
        if b"\0" in head[:8192]:
            continue  # binary
        problems += secret_problems(rel, head.decode("utf-8", errors="replace"))
    return problems


def main() -> int:
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                          text=True, check=True).stdout.strip()
    problems = check(root)
    files = len(committable_files(root))
    if problems:
        print(f"Repository hygiene: {len(problems)} problem(s) in {files} committable files")
        for p in problems:
            print("  " + p)
        return 1
    print(f"Repository hygiene: OK ({files} committable files checked)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
