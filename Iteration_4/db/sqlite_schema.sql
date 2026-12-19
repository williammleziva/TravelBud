-- SQLite schema for telemetry.
CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    q_id INTEGER,
    step_number INTEGER NOT NULL,
    call_type TEXT NOT NULL CHECK (call_type IN ('model', 'tool')),
    tool_name TEXT,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    tokens_in INTEGER,
    tokens_out INTEGER,
    estimated_cost_usd REAL,
    rss_mb REAL,
    outcome TEXT NOT NULL CHECK (outcome IN ('success', 'error')),
    error_type TEXT
);

CREATE INDEX IF NOT EXISTS idx_telemetry_run ON telemetry(run_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_q ON telemetry(q_id);
