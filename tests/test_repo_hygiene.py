"""tools/check_repo_hygiene.py: nothing large, private or secret is committable."""

import os
import shutil
import subprocess

import pytest

from tools import check_repo_hygiene as hygiene

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.mark.parametrize("rel", [
    "dataset/test/test/stego/image_1.png", "archive (1)/x.png", "dataset.zip",
    "models/spatial_srnet.pt", "app/explain/output/req_1.png", "logs/requests.log",
    ".env", "config/.env.production",
])
def test_forbidden_paths_flagged(rel):
    assert hygiene.path_problems(rel)


@pytest.mark.parametrize("rel", [
    ".env.example", "models/spatial_srnet_history.json", "app/main.py", "docs/reproducibility.md",
])
def test_allowed_paths_pass(rel):
    assert hygiene.path_problems(rel) == []


# Built by concatenation so this file does not trip the scan itself.
@pytest.mark.parametrize("line", [
    "-----BEGIN " + "PRIVATE KEY-----",
    "key = 'AKIA" + "ABCDEFGHIJKLMNOP'",
    "token: gh" + "p_" + "a" * 36,
    "API_KEY = \"" + "s3cr3t-value-123" + "\"",
    "password='" + "hunter2hunter2" + "'",
])
def test_secret_like_lines_flagged(line):
    assert hygiene.secret_problems("f.py", line)


@pytest.mark.parametrize("line", [
    "secret = os.path.join(PROJECT_ROOT, 'models')",
    "STEGOSHIELD_CORS_ORIGINS=",
    "password = os.environ['DB_PASSWORD']",
    "api_key = 'placeholder-value'  # hygiene: allow",
])
def test_ordinary_lines_pass(line):
    assert hygiene.secret_problems("f.py", line) == []


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_repository_is_clean():
    inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=PROJECT_ROOT,
                            capture_output=True, text=True)
    if inside.returncode != 0:
        pytest.skip("not a git checkout (e.g. an exported copy), so committable files are unknown")
    assert hygiene.check(PROJECT_ROOT) == []
