"""tools/check_repo_hygiene.py: nothing large, private or secret is committable."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools import check_repo_hygiene as hygiene

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.mark.parametrize("rel", [
    "dataset/test/test/stego/image_1.png", "archive (1)/x.png", "dataset.zip",
    "models/spatial_srnet.pt", "app/explain/output/req_1.png", "logs/requests.log",
    ".env", "config/.env.production",
    ".audit_tmp_1225/test.jpg", ".runtime_tmp_1225/demo.png", "jpeg dataset/x.jpg",
    "credentials/client_secret_demo.json", "accounts/private.sqlite3-wal", "private.key",
    "automation/watcher.env", "config/project-firebase-adminsdk-abc.json",
    "config/SERVICE-ACCOUNT.json",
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


@pytest.mark.skipif(not shutil.which("git") or not shutil.which("pwsh"), reason="needs Git and PowerShell")
def test_cleanup_keeps_local_copies_and_unrelated_staging(tmp_path):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True,
                              capture_output=True, text=True).stdout.splitlines()

    git("init", "-q")
    (tmp_path / "tools").mkdir()
    for rel in [".gitignore", "tools/untrack_release_artifacts.ps1", "tools/check_repo_hygiene.py"]:
        shutil.copyfile(Path(PROJECT_ROOT) / rel, tmp_path / rel)
    files = ["models/jpeg_dctr.npz", "models/spatial_srnet.pt", "models/spatial_srnet_robust.pt",
             "models/stego_locator.pt", "final report 1/C4_Major_Project_Report.pdf"]
    for rel in files:
        path = tmp_path / rel
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"local fixture")
    git("add", "-f", "--", *files)
    git("add", ".gitignore")
    for _ in range(2):
        subprocess.run(["pwsh", "-NoProfile", "-File", "tools/untrack_release_artifacts.ps1",
                        "-Python", sys.executable], cwd=tmp_path, check=True)
        assert git("ls-files") == [".gitignore"]
        assert all((tmp_path / rel).read_bytes() == b"local fixture" for rel in files)
    assert not hygiene.check(str(tmp_path))


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_repository_is_clean():
    inside = subprocess.run(["git", "rev-parse", "--is-inside-work-tree"], cwd=PROJECT_ROOT,
                            capture_output=True, text=True)
    if inside.returncode != 0:
        pytest.skip("not a git checkout (e.g. an exported copy), so committable files are unknown")
    assert hygiene.check(PROJECT_ROOT) == []
