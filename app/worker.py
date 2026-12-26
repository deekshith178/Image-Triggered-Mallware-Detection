"""Dedicated inference process. Run with python -m app.worker."""
import asyncio
import hashlib
import io
import logging
import time
from pathlib import Path

from starlette.datastructures import Headers, UploadFile

from app import jobs, reports

log = logging.getLogger("stegoshield.worker")


async def process(backend, job, analyze, output_dir):
    raw = backend.redis.get(jobs.PREFIX + "upload:" + job["id"])
    if not raw or hashlib.sha256(raw).hexdigest() != job["sha256"]:
        backend.finish(job, error="Upload unavailable. Submit the image again.")
        return
    upload = UploadFile(io.BytesIO(raw), filename=job["filename"],
                        headers=Headers({"content-type": job["content_type"]}))
    path = None
    try:
        record = await analyze(upload)
        record["retention"]["policy"] = (
            "The temporary Redis upload is removed after processing. PostgreSQL reports and "
            f"heatmaps expire after {reports.RETENTION_SECONDS} seconds or earlier on eviction.")
        path = Path(output_dir) / (record["analysis_id"] + ".png")
        heatmap = path.read_bytes() if path.is_file() else None
    except Exception:
        log.exception("Analysis failed for job %s", job["id"])
        backend.finish(job, error="Analysis failed. No verdict was produced.")
        return
    finally:
        await upload.close()
        if path is not None:
            path.unlink(missing_ok=True)
    backend.finish(job, record=record, heatmap=heatmap)


def work(backend, analyze, output_dir):
    backend.initialize()
    next_cleanup = 0
    while True:
        try:
            if time.monotonic() >= next_cleanup:
                backend.maintain()
                reports.prune_expired_files(output_dir, reports.RETENTION_SECONDS)
                next_cleanup = time.monotonic() + 15
            backend.redis.set(jobs.HEARTBEAT, "1", ex=jobs.LEASE)
            signal = backend.redis.brpop(jobs.QUEUE, timeout=2)
            job = backend.claim(signal[1].decode("ascii") if signal else None)
            if job:
                asyncio.run(process(backend, job, analyze, output_dir))
        except Exception as exc:
            log.error("Job backend unavailable (%s). Retrying.", type(exc).__name__)
            time.sleep(3)


if __name__ == "__main__":
    from app.main import app, _readiness, _run_analysis, EXPLAIN_DIR
    backend = app.state.backend
    if backend is None:
        raise SystemExit("Set both PostgreSQL and Redis URLs before starting the worker.")
    if not _readiness()["ready"]:
        raise SystemExit("Required model unavailable. Check the worker's checkpoint mount.")
    work(backend, _run_analysis, EXPLAIN_DIR)
