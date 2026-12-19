-- TravelBud PostgreSQL schema.
-- Run against a local Postgres database:
--   createdb travelbud_db
--   psql travelbud_db -f postgres_schema.sql

-- One row per model call or tool call, written by agent/governance.py.
CREATE TABLE IF NOT EXISTS telemetry (
    id                  SERIAL PRIMARY KEY,
    run_id              TEXT NOT NULL,
    q_id                INTEGER,
    step_number         INTEGER NOT NULL,
    call_type           TEXT NOT NULL CHECK (call_type IN ('model', 'tool')),
    tool_name           TEXT,
    started_at          TIMESTAMPTZ NOT NULL,
    finished_at         TIMESTAMPTZ NOT NULL,
    latency_ms          NUMERIC(10,2) NOT NULL,
    tokens_in           INTEGER,
    tokens_out          INTEGER,
    estimated_cost_usd  NUMERIC(10,6),
    rss_mb              NUMERIC(10,2),
    outcome             TEXT NOT NULL CHECK (outcome IN ('success', 'error')),
    error_type          TEXT
);

CREATE INDEX IF NOT EXISTS idx_telemetry_run ON telemetry(run_id);
CREATE INDEX IF NOT EXISTS idx_telemetry_q ON telemetry(q_id);

-- The answer key for evaluation. Does not change as the agent improves.
CREATE TABLE IF NOT EXISTS golden_qa (
    id                  SERIAL PRIMARY KEY,
    question            TEXT NOT NULL,
    ground_truth_answer TEXT NOT NULL,
    expected_tools      TEXT[] NOT NULL DEFAULT '{}',
    difficulty          TEXT NOT NULL DEFAULT 'medium' CHECK (difficulty IN ('easy', 'medium', 'hard'))
);

-- One row per golden_qa item per daily eval run.
CREATE TABLE IF NOT EXISTS eval_results (
    id              SERIAL PRIMARY KEY,
    run_id          TEXT NOT NULL,
    golden_qa_id    INTEGER NOT NULL REFERENCES golden_qa(id),
    agent_answer    TEXT NOT NULL,
    correctness     NUMERIC(3,2) NOT NULL,
    groundedness    NUMERIC(3,2) NOT NULL,
    completeness    NUMERIC(3,2) NOT NULL,
    policy_compliance NUMERIC(3,2) NOT NULL,
    judge_notes     TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

