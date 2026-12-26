CREATE TABLE IF NOT EXISTS stego_jobs (
    id text PRIMARY KEY,
    owner text NOT NULL,
    state text NOT NULL DEFAULT 'queued' CHECK (state IN ('queued','running','completed','failed')),
    created_at timestamptz NOT NULL DEFAULT now(),
    expires_at timestamptz NOT NULL,
    attempts integer NOT NULL DEFAULT 0,
    lease_until timestamptz,
    filename text,
    content_type text,
    sha256 text NOT NULL,
    analysis_id text UNIQUE,
    record jsonb,
    heatmap bytea,
    error text
);
CREATE INDEX IF NOT EXISTS stego_jobs_owner_time ON stego_jobs (owner,created_at DESC);
CREATE INDEX IF NOT EXISTS stego_jobs_expiry ON stego_jobs (expires_at);
CREATE INDEX IF NOT EXISTS stego_jobs_pending ON stego_jobs (created_at)
    WHERE state IN ('queued','running');
