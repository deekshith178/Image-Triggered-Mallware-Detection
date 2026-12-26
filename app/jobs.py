"""PostgreSQL job ledger and report store. Redis holds short-lived uploads and dispatches IDs."""
import hashlib
import json
import os
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from app import reports
from app.config import env_int

PREFIX = "stegoshield:v1:"
QUEUE = PREFIX + "queue"
HEARTBEAT = PREFIX + "worker"
TTL = env_int("STEGOSHIELD_QUEUE_TTL", 900, 60, 3600)
LEASE = env_int("STEGOSHIELD_JOB_LEASE", 180, 10, 900)
MAX_PENDING = env_int("STEGOSHIELD_QUEUE_LIMIT", 32, 1, 500)
PER_USER = env_int("STEGOSHIELD_USER_QUEUE_LIMIT", 4, 1, 100)


class Unavailable(Exception):
    pass


class QueueFull(Exception):
    pass


def configured():
    pg = os.environ.get("STEGOSHIELD_DATABASE_URL", "").strip()
    redis = os.environ.get("STEGOSHIELD_REDIS_URL", "").strip()
    if not pg and not redis:
        return None
    if not pg or not redis:
        raise RuntimeError("Configure both STEGOSHIELD_DATABASE_URL and STEGOSHIELD_REDIS_URL")
    return Backend(pg, redis)


class Backend:
    def __init__(self, dsn, redis_url):
        import psycopg
        from psycopg.rows import dict_row
        from redis import Redis
        self.db = psycopg
        self.row = dict_row
        self.dsn = dsn
        self.redis = Redis.from_url(redis_url, socket_timeout=5, socket_connect_timeout=3,
                                    max_connections=64, decode_responses=False)
        self._init = threading.Lock()
        self._initialized = False

    @contextmanager
    def connection(self):
        with self.db.connect(self.dsn, row_factory=self.row, connect_timeout=4,
                             options="-c statement_timeout=8000 -c lock_timeout=4000") as conn:
            yield conn

    def initialize(self):
        with self._init:
            if self._initialized:
                return
            with self.connection() as conn:
                conn.execute("SELECT pg_advisory_xact_lock(71483001)")
                conn.execute(Path(__file__).with_name("jobs.sql").read_text(encoding="utf-8"))
            self._initialized = True

    def ready(self):
        self.initialize()
        with self.connection() as conn:
            conn.execute("SELECT 1 FROM stego_jobs LIMIT 1")
        return bool(self.redis.exists(HEARTBEAT))

    def enqueue(self, owner, filename, content_type, data):
        if not self.ready():
            raise Unavailable()
        job = uuid.uuid4().hex
        key = PREFIX + "upload:" + job
        # Publish before commit. An early consumer may miss the row; the SQL sweep
        # below recovers missed wakeups and jobs abandoned by a crashed worker.
        with self.connection() as conn:
            conn.execute("SELECT pg_advisory_xact_lock(71483002)")
            counts = conn.execute("""
                SELECT count(*) AS total, count(*) FILTER (WHERE owner=%s) AS mine
                FROM stego_jobs WHERE state IN ('queued','running') AND expires_at > now()
            """, (owner,)).fetchone()
            if counts["total"] >= MAX_PENDING or counts["mine"] >= PER_USER:
                raise QueueFull()
            conn.execute("""
                INSERT INTO stego_jobs (id,owner,filename,content_type,sha256,expires_at)
                VALUES (%s,%s,%s,%s,%s,now()+%s*interval '1 second')
            """, (job, owner, filename, content_type, hashlib.sha256(data).hexdigest(), TTL))
            with self.redis.pipeline() as pipe:
                pipe.set(key, data, ex=TTL)
                pipe.lpush(QUEUE, job)
                pipe.ltrim(QUEUE, 0, MAX_PENDING - 1)
                pipe.execute()
        return job

    def claim(self, preferred=None):
        with self.connection() as conn:
            return conn.execute("""
                WITH candidate AS (
                    SELECT id FROM stego_jobs WHERE expires_at > now() AND attempts < 3
                    AND (state='queued' OR (state='running' AND lease_until < now()))
                    ORDER BY (id=%s) DESC, created_at LIMIT 1 FOR UPDATE SKIP LOCKED
                )
                UPDATE stego_jobs j SET state='running', attempts=j.attempts+1,
                    lease_until=now()+%s*interval '1 second'
                FROM candidate c WHERE j.id=c.id
                RETURNING j.id,j.filename,j.content_type,j.sha256,j.attempts
            """, (preferred or "", LEASE)).fetchone()

    def finish(self, job, record=None, heatmap=None, error=None):
        # The attempt number fences off late results after a lease has been reclaimed.
        with self.connection() as conn:
            updated = conn.execute("""
                UPDATE stego_jobs SET state=%s, record=%s::jsonb, analysis_id=%s,
                    heatmap=%s, error=%s, filename=NULL, content_type=NULL, lease_until=NULL,
                    expires_at=now()+%s*interval '1 second'
                WHERE id=%s AND attempts=%s AND state='running' AND expires_at>now()
                RETURNING id
            """, ("failed" if error else "completed",
                  json.dumps(record, allow_nan=False) if record else None,
                  record["analysis_id"] if record else None, heatmap, error,
                  reports.RETENTION_SECONDS, job["id"], job["attempts"])).fetchone()
        if updated:
            self.redis.delete(PREFIX + "upload:" + job["id"])

    def maintain(self):
        with self.connection() as conn:
            conn.execute("""
                UPDATE stego_jobs SET state='failed', error='Worker retry limit reached.',
                    filename=NULL, content_type=NULL, lease_until=NULL
                WHERE state='running' AND attempts>=3 AND lease_until < now()
            """)
            conn.execute("DELETE FROM stego_jobs WHERE expires_at <= now()")
            conn.execute("""
                DELETE FROM stego_jobs WHERE id IN (
                  SELECT id FROM stego_jobs WHERE state IN ('completed','failed')
                  ORDER BY expires_at DESC OFFSET %s)
            """, (reports.MAX_RECORDS,))

    def status(self, owner, job):
        self.initialize()
        with self.connection() as conn:
            return conn.execute("""
                SELECT id,state,error,record,extract(epoch FROM expires_at)::float8 AS expiry
                FROM stego_jobs WHERE owner=%s AND id=%s AND expires_at>now()
            """, (owner, job)).fetchone()

    def history(self, owner):
        self.initialize()
        with self.connection() as conn:
            return conn.execute("""
                SELECT id,state,analysis_id,record->'analysis'->>'verdict' AS verdict,
                    created_at,expires_at FROM stego_jobs WHERE owner=%s AND expires_at>now()
                ORDER BY created_at DESC LIMIT 50
            """, (owner,)).fetchall()

    def report(self, owner, analysis_id, image=False):
        self.initialize()
        with self.connection() as conn:
            sql = ("SELECT heatmap AS value " if image else "SELECT record AS value ")
            row = conn.execute(sql + """
                FROM stego_jobs WHERE owner=%s AND analysis_id=%s
                AND state='completed' AND expires_at>now()
            """, (owner, analysis_id)).fetchone()
        return row["value"] if row else None

# All API processes share these rolling windows. Redis supplies the clock.
_RATE = """
local now = redis.call('TIME')
local ms = tonumber(now[1])*1000 + math.floor(tonumber(now[2])/1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ms-60000)
if redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[1]) then
    local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
    return math.max(1,math.ceil((tonumber(oldest[2])+60000-ms)/1000))
end
redis.call('ZADD',KEYS[1],ms,ARGV[2])
redis.call('EXPIRE',KEYS[1],61)
return 0
"""


def shared_limit(redis, key, limit):
    name = PREFIX + "limit:" + key[0] + ":" + key[1]
    return redis.eval(_RATE, 1, name, limit, uuid.uuid4().hex)

# Bound accepted uploads across API replicas. Abandoned reservations expire.
_RESERVE = """
local now = redis.call('TIME')
local ms = tonumber(now[1])*1000 + math.floor(tonumber(now[2])/1000)
for i=1,2 do
    redis.call('ZREMRANGEBYSCORE', KEYS[i], '-inf', ms)
    if redis.call('ZCARD', KEYS[i]) >= tonumber(ARGV[i]) then return i end
end
for i=1,2 do
    redis.call('ZADD', KEYS[i], ms+180000, ARGV[3])
    redis.call('EXPIRE', KEYS[i], 181)
end
return 0
"""


def reserve(redis, owner, token, personal, total):
    return redis.eval(_RESERVE, 2, PREFIX+"active:user:"+owner, PREFIX+"active:all",
                      personal, total, token)


def release(redis, owner, token):
    with redis.pipeline() as pipe:
        pipe.zrem(PREFIX+"active:user:"+owner, token)
        pipe.zrem(PREFIX+"active:all", token)
        pipe.execute()
