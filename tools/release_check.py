"""Record local release evidence without uploading data or loading model weights.

Run from the project root with python -m tools.release_check.
Exit 1 means at least one automated check failed. Passing is not release approval.
"""
from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import httpx

from tools.check_repo_hygiene import check

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    if not path.is_file():
        return None
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def check_models(root):
    models = root / "models"
    policy = json.loads((models / "decision_policy.json").read_text(encoding="utf-8"))
    provenance = json.loads((models / "provenance.json").read_text(encoding="utf-8"))
    hashes = {name: digest(models / name) for name in (
        "spatial_srnet.pt", "jpeg_dctr.npz", "spatial_srnet_robust.pt",
        "stego_locator.pt", "decision_policy.json", "provenance.json")}
    checks = {}
    for name, expected in (("spatial_srnet.pt", provenance.get("spatial_checkpoint_sha256")),
                           ("jpeg_dctr.npz", policy.get("jpeg_model_sha256"))):
        checks[name] = bool(expected and hashes[name] == expected)
    checks["jpeg_review_only"] = (
        policy.get("jpeg_decides_stego") is False
        and policy.get("jpeg_clean_threshold", "missing") is None
        and policy.get("jpeg_stego_threshold", "missing") is None
    )
    return checks, hashes


def check_dashboard_assets(client, page):
    """Catch partial deployments even when the dashboard HTML returns 200."""
    static = ROOT / "app" / "static"
    pattern = r'(?:href|src)="(/static/([\w.-]+\.(?:css|js))\?v=\d+)"'
    assets = re.findall(pattern, (static / "index.html").read_text(encoding="utf-8"))
    if not assets or re.findall(pattern, page.text) != assets:
        return False
    for url, name in [("/sw.js", "sw.js"), *assets]:
        path = static / name
        if not path.is_file():
            return False
        response = client.get(url)
        types = {"text/css"} if name.endswith(".css") else {"application/javascript", "text/javascript"}
        if response.status_code != 200 or response.headers.get("content-type", "").split(";")[0] not in types:
            return False
        if response.text.replace("\r\n", "\n") != path.read_text(encoding="utf-8"):
            return False
    return True


def check_service(client, page=None):
    # Never send credentials or follow redirects. Record only booleans.
    if page is None:
        page = client.get("/", headers={"Accept": "text/html"})
    ready = client.get("/ready")
    info = ready.json() if ready.status_code == 200 else {}
    return {
        "dashboard": page.status_code == 200 and 'id="loginForm"' in page.text
                     and "no-store" in page.headers.get("cache-control", ""),
        "dashboard_assets": page.status_code == 200 and check_dashboard_assets(client, page),
        "ready": info.get("ready") is True and info.get("degraded") is False,
        "anonymous_upload_blocked": client.post("/analyze").status_code == 401,
        "anonymous_report_blocked": client.get("/reports/req_1234567890123_abcdefabcdef.html").status_code == 401,
        "anonymous_gmail_blocked": client.get("/gmail").status_code == 401,
        "anonymous_history_blocked": client.get("/history").status_code == 401,
        "anonymous_profile_blocked": client.post("/profile").status_code == 401,
    }


def differences(lock):
    mismatch = {}
    for line in lock.read_text(encoding="utf-8").splitlines():
        line = line.partition("#")[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([\w.-]+)==([\w.+-]+)", line)
        if not match:
            raise ValueError("Expected an exact package pin")
        package, expected = match.groups()
        try:
            actual = metadata.version(package)
        except metadata.PackageNotFoundError:
            actual = None
        if actual != expected and not (package in {"torch", "torchvision"} and actual == expected + "+cpu"):
            mismatch[package] = {"expected": expected, "installed": actual}
    return mismatch


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True,
                          text=True, timeout=60).stdout.strip()


def main():
    lock = ROOT / "requirements-lock.txt"
    checks, hashes = check_models(ROOT)
    problems = check(str(ROOT))
    changed = differences(lock)
    firebase_lock = ROOT / "requirements-firebase.txt"
    firebase_active = False
    checks.update(clean_tree=not git("status", "--porcelain"),
                  hygiene=not problems, pinned_environment=not changed)
    try:
        with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False,
                          timeout=10, follow_redirects=False) as client:
            page = client.get("/", headers={"Accept": "text/html"})
            checks.update(check_service(client, page))
            firebase_active = 'data-project="' in page.text
            if firebase_active:
                changed.update(differences(firebase_lock))
                checks["pinned_environment"] = not changed
    except (httpx.HTTPError, ValueError, AttributeError):
        checks["local_service"] = False
    report = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Local preflight only. Requires independent release review.",
        "commit": git("rev-parse", "HEAD"), "python": platform.python_version(),
        "requirements_sha256": digest(lock), "models_sha256": hashes,
        "firebase_requirements_sha256": digest(firebase_lock),
        "firebase_detected": firebase_active,
        "dependency_differences": changed, "hygiene_findings": problems,
        "checks": checks, "failed": [name for name, ok in checks.items() if not ok],
    }
    output = ROOT / "reports" / "local-release-check.json"
    output.parent.mkdir(exist_ok=True)
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(output)
    for name, ok in checks.items():
        print("PASS" if ok else "FAIL", name)
    print(output)
    return int(bool(report["failed"]))


if __name__ == "__main__":
    sys.exit(main())
