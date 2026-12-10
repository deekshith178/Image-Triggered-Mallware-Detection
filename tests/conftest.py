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
