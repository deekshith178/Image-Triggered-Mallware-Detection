"""
Shared test setup.

The final verdict depends on the decision policy file (models/decision_policy.json, fitted on
validation data by tools/evaluate_decision_policy.py). Tests run against the built-in policy
(legacy 0.55 / 0.35 band plus abstention) so that a re-fitted file never changes their
expectations; tests of the shipped file opt back in with the `shipped_policy` fixture.
"""

import pytest

from app.ensemble import decision_policy


@pytest.fixture(autouse=True)
def builtin_decision_policy(monkeypatch, tmp_path_factory):
    missing = tmp_path_factory.getbasetemp() / "no_decision_policy.json"
    monkeypatch.setenv(decision_policy.POLICY_FILE_ENV, str(missing))


@pytest.fixture
def shipped_policy(monkeypatch):
    monkeypatch.delenv(decision_policy.POLICY_FILE_ENV, raising=False)


@pytest.fixture(autouse=True)
def authenticated_api_client(request, monkeypatch):
    """Give existing functional tests a real, ephemeral API identity."""
    import sys
    if "app.main" not in sys.modules or request.module.__name__.endswith(("test_access_control", "test_cloud_accounts", "test_personal")):
        return
    import secrets
    from fastapi.testclient import TestClient
    from app.main import app
    from app.access import Access, digest

    secret = secrets.token_urlsafe(32)
    monkeypatch.setenv("STEGOSHIELD_MAX_INFLIGHT", "8")
    monkeypatch.setenv("STEGOSHIELD_USER_INFLIGHT", "8")
    monkeypatch.setattr(app.state, "access", Access({"fixture": digest(secret)}))
    original = TestClient.build_request

    def signed(client, *args, **kwargs):
        req = original(client, *args, **kwargs)
        if client.app is app:
            req.url = req.url.copy_with(scheme="https")
            req.headers.setdefault("Authorization", "Bearer fixture:" + secret)
        return req

    monkeypatch.setattr(TestClient, "build_request", signed)
