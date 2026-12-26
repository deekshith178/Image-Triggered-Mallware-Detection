"""API and worker contract checks, plus opt-in live PostgreSQL and Redis tests."""
import asyncio
import hashlib
import io
import os
import time
import uuid
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import jobs, main, worker


def png():
    b = io.BytesIO()
    Image.linear_gradient("L").convert("RGB").save(b, "PNG")
    return b.getvalue()


def upload(client, url="/jobs", **kwargs):
    return client.post(url, files={"file": ("image.png", png(), "image/png")}, **kwargs)


@pytest.fixture
def site(monkeypatch):
    backend = Mock()
    backend.redis.eval.return_value = 0
    backend.enqueue.return_value = uuid.uuid4().hex
    monkeypatch.setattr(main.app.state, "backend", backend)
    with TestClient(main.app) as client:
        yield client, backend


def test_partial_configuration_fails(monkeypatch):
    monkeypatch.setenv("STEGOSHIELD_DATABASE_URL", "configured")
    monkeypatch.delenv("STEGOSHIELD_REDIS_URL", raising=False)
    with pytest.raises(RuntimeError):
        jobs.configured()


def test_queue_access_and_validation(site):
    c, backend = site
    assert c.post("/jobs", files={"file": ("bad.png", b"bad", "image/png")}).status_code == 400
    backend.enqueue.assert_not_called()
    r = upload(c, "/analyze", headers={"Prefer": "respond-async"})
    assert r.status_code == 202 and r.headers["location"] == r.json()["status_url"]
    assert backend.enqueue.call_args.args[0] == "fixture"
    assert backend.enqueue.call_args.args[-1] == png()
    url = r.json()["status_url"]
    backend.status.return_value = None
    assert c.get(url).status_code == 404
    backend.status.assert_called_with("fixture", r.json()["id"])
    backend.status.return_value = {"state": "running", "error": None}
    assert c.get(url).json()["state"] == "running"
    backend.history.return_value = []
    assert c.get("/jobs").json() == []
    backend.history.assert_called_once_with("fixture")
    assert c.get("/jobs/bad").status_code == 404


def test_unavailable_and_full(site):
    c, backend = site
    backend.enqueue.side_effect = jobs.QueueFull()
    assert upload(c).status_code == 429
    backend.enqueue.side_effect = RuntimeError("sensitive backend data")
    r = upload(c)
    assert r.status_code == 503 and "sensitive" not in r.text
    backend.redis.eval.side_effect = RuntimeError("offline")
    assert upload(c).status_code == 503
    assert c.get("/health").status_code == 200


def test_processed_result_and_downloads(site, tmp_path, monkeypatch):
    c, backend = site
    ident = "req_1234567890123_abcdefabcdef"
    job = {"id": uuid.uuid4().hex, "filename": "image.png", "content_type": "image/png",
           "sha256": hashlib.sha256(png()).hexdigest()}
    backend.redis.get.return_value = png()
    async def analyze(file):
        assert await file.read() == png()
        (tmp_path / (ident + ".png")).write_bytes(png())
        return {"analysis_id": ident, "analysis": {"verdict": "UNCERTAIN"}, "retention": {},
                "input": {}, "duration_ms": 2, "analysed_at_utc": "2026-12-25T00:00:00Z"}
    asyncio.run(worker.process(backend, job, analyze, tmp_path))
    assert not list(tmp_path.iterdir())
    record = backend.finish.call_args.kwargs["record"]
    assert backend.finish.call_args.kwargs["heatmap"] == png()
    backend.status.return_value = {"state": "completed", "record": record, "expiry": time.time()+60}
    row = c.get("/jobs/" + job["id"]).json()
    assert row["result"]["verdict"] == "UNCERTAIN"
    assert upload(c, "/analyse").json() == row["result"]
    backend.report.return_value = None
    assert c.get(row["result"]["report"]["json_url"]).status_code == 404
    backend.report.assert_called_with("fixture", ident)
    backend.report.return_value = png()
    assert c.get("/explain/" + ident + ".png").content == png()
    backend.report.assert_called_with("fixture", ident, True)


@pytest.mark.parametrize("value", [None, b"corrupt"])
def test_expired_or_corrupt_payload_never_scanned(value, tmp_path):
    backend = Mock()
    backend.redis.get.return_value = value
    analyze = Mock()
    asyncio.run(worker.process(backend, {"id":"abc", "sha256":"missing"}, analyze, tmp_path))
    analyze.assert_not_called()
    assert "unavailable" in backend.finish.call_args.kwargs["error"]


@pytest.mark.skipif(not os.environ.get("STEGO_TEST_PG") or not os.environ.get("STEGO_TEST_REDIS"),
                    reason="requires isolated PostgreSQL and Redis test services")
def test_live_backend(tmp_path):
    # Dedicated disposable instances only. A second backend represents an API restart.
    def connect():
        return jobs.Backend(os.environ["STEGO_TEST_PG"], os.environ["STEGO_TEST_REDIS"])
    backend = connect()
    backend.initialize()
    backend.redis.set(jobs.HEARTBEAT, "1", ex=20)
    owner = uuid.uuid4().hex
    assert jobs.shared_limit(backend.redis, ("requests", owner), 1) == 0
    assert jobs.shared_limit(connect().redis, ("requests", owner), 1) > 0
    assert jobs.reserve(backend.redis, owner, "a", 1, 1) == 0
    assert jobs.reserve(connect().redis, owner, "b", 1, 1) == 1
    assert jobs.reserve(connect().redis, "another", "c", 1, 1) == 2
    jobs.release(backend.redis, owner, "a")
    job_id = backend.enqueue(owner, "sample.png", "image/png", png())
    signal = backend.redis.brpop(jobs.QUEUE, timeout=2)
    assert signal[1].decode() == job_id
    job = backend.claim(job_id)
    assert job["id"] == job_id and backend.claim(job_id) is None
    with backend.connection() as db:
        db.execute("UPDATE stego_jobs SET lease_until=now()-interval '1 second' WHERE id=%s", (job_id,))
    next_job = backend.claim(job_id)
    backend.finish(job, error="late worker")
    assert backend.status(owner, job_id)["state"] == "running"
    async def analyze(file):
        assert await file.read() == png()
        ident = main.reports.new_analysis_id()
        (tmp_path / (ident + ".png")).write_bytes(png())
        return {"analysis_id": ident, "analysis":{"verdict":"CLEAN"}, "retention":{}}
    asyncio.run(worker.process(backend, next_job, analyze, tmp_path))
    assert not backend.redis.exists(jobs.PREFIX + "upload:" + job_id)
    api = connect()
    row = api.status(owner, job_id)
    assert row["state"] == "completed"
    ident = row["record"]["analysis_id"]
    assert api.report(owner, ident) == row["record"]
    assert api.report(owner, ident, True) == png()
    assert api.status("other", job_id) is None and api.report("other", ident) is None
    assert api.history(owner)[0]["verdict"] == "CLEAN"
    with backend.connection() as db:
        db.execute("UPDATE stego_jobs SET expires_at=now()-interval '1 second' WHERE id=%s", (job_id,))
    assert api.report(owner, ident) is None
    backend.maintain()
    assert not api.history(owner)

def test_real_scoring_worker_to_dashboard(site, monkeypatch, tmp_path):
    from app.ensemble import fusion
    import json
    c, backend = site
    monkeypatch.setattr(main, "EXPLAIN_DIR", str(tmp_path))
    monkeypatch.setattr(fusion, "EXPLAIN_DIR", str(tmp_path))
    r = upload(c)
    assert r.status_code == 202
    name, mime, data = backend.enqueue.call_args.args[1:]
    backend.redis.get.return_value = data
    job = {"id": r.json()["id"], "filename": name, "content_type": mime,
           "sha256": hashlib.sha256(data).hexdigest()}
    asyncio.run(worker.process(backend, job, main._run_analysis, tmp_path))
    record = json.loads(json.dumps(backend.finish.call_args.kwargs["record"], allow_nan=False))
    backend.status.return_value = {"state":"completed", "record":record, "expiry":time.time()+60}
    output = c.get(r.headers["location"]).json()["result"]
    assert output["input"]["sha256"] == job["sha256"]
    assert output["verdict"] in ("CLEAN", "UNCERTAIN", "STEGO_DETECTED")
    backend.report.return_value = record
    for key in ["html_url", "json_url"]:
        assert c.get(output["report"][key]).status_code == 200


def test_distributed_upload_limits(site):
    client, backend = site
    backend.redis.eval.side_effect = [0, 0, 1, 0, 0, 2]
    assert upload(client).status_code == 429
    assert upload(client).status_code == 503
    backend.enqueue.assert_not_called()


def test_phase4_credentials(tmp_path, monkeypatch):
    import sys
    from tools import phase4
    monkeypatch.setattr(phase4, "ROOT", tmp_path)
    monkeypatch.setattr(phase4, "ENV", tmp_path / ".env.phase4")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["phase4", "init"])
    phase4.main()
    initial = phase4.ENV.read_bytes()
    with pytest.raises(SystemExit):
        phase4.main()
    assert phase4.ENV.read_bytes() == initial
    assert len(set(initial.splitlines())) == 2
