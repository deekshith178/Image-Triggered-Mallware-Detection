# PostgreSQL and Redis scans

The local setup runs the API and worker in the existing Python environment. Docker Compose runs PostgreSQL 17 and Redis 7.4 on loopback ports 55432 and 56379. Use a working Docker installation, the project dependencies and the required spatial checkpoint. Configure a [dashboard account](access.md) before using the API.

## First launch

Run from the repository root in PowerShell. Run `init` once. It writes random local service passwords to the ignored `.env.phase4`. Keep this file private and preserve it with the database volume.

```powershell
.\.venv\Scripts\python.exe -m pip install "psycopg[binary]==3.2.10" "redis==6.4.0"
.\.venv\Scripts\python.exe -m tools.phase4 init
.\.venv\Scripts\python.exe -m tools.phase4 up
.\.venv\Scripts\python.exe -m tools.phase4 worker
```

Leave the worker running. Start the API in another terminal from the same folder.

```powershell
.\.venv\Scripts\python.exe -m tools.phase4 api
```

Check [readiness](http://127.0.0.1:8000/ready) for `background_ready` and `ready`, then open [the dashboard](http://127.0.0.1:8000/). Submit an image, check **My recent scans** and download its report. Stop both Python processes before running `python -m tools.phase4 down` in the activated environment. Wait for pending work to finish first. The PostgreSQL volume persists across stops. Redis data does not.

For existing services, give the API and worker the same `STEGOSHIELD_DATABASE_URL` and `STEGOSHIELD_REDIS_URL` through protected configuration. Use a dedicated database and Redis instance. Run `python -m app.worker` and the existing Uvicorn command separately. The database role needs permission to create the initial table and indexes in `app/jobs.sql`. Without either URL the API uses the original synchronous in-memory mode. Setting only one URL prevents startup.

## API and recovery

- Submit multipart field `file` to `POST /jobs`, or use `POST /analyze` with `Prefer: respond-async`. A 202 response includes a status URL. Poll with the original credentials. A completed job includes a `result`. A failed job has no verdict.
- `GET /jobs` lists up to 50 recent jobs for the authenticated account. Reports and heatmaps use the original account. Avoid reassigning a username while its retained data exists.
- Without the preference header, `/analyze` and `/analyse` wait up to 100 seconds. A 504 response includes the existing job location. Check history before resubmitting. Direct `/report`, tile explanation, localization and disarm remain synchronous.
- Redis schedules job IDs and temporarily holds image bytes with a default 900-second expiry. Redis persistence is disabled in the provided Compose file. Loss of an upload requires resubmission. Redis also shares rate windows and upload reservations. Set upstream request timeouts below the 180-second reservation lifetime.
- PostgreSQL holds job state, metadata, completed reports and heatmaps. Interrupted workers can reclaim a job after the 180-second lease, up to three attempts. Late results cannot replace a newer attempt. Set the lease above measured worst-case inference time.
- Defaults allow 32 pending jobs and four per account. Tune `STEGOSHIELD_QUEUE_LIMIT`, `STEGOSHIELD_USER_QUEUE_LIMIT`, `STEGOSHIELD_QUEUE_TTL` and `STEGOSHIELD_JOB_LEASE` in both processes. Completed records expire after one hour by default. Worker maintenance also trims the global store to the newest 50 finished records. Run the worker continuously for cleanup.

## Live verification

Use disposable, empty services for tests. Set `STEGO_TEST_PG` and `STEGO_TEST_REDIS` to their isolated URLs, leaving the normal backend variables unset. Run `python -m pytest tests/test_background_jobs.py::test_live_backend -q`. This test writes queue entries and exercises cleanup. Never point it at a production database. Verify the full dashboard and worker flow before deployment.
