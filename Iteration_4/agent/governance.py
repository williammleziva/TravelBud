"""Run model and tool calls through telemetry governance.

Telemetry uses local SQLite by default, with optional PostgreSQL and CSV
backends.
"""
import csv
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil
import psycopg2


USE_DB = os.environ.get("USE_DB", "True").lower() == "true"
TELEMETRY_BACKEND = os.environ.get("TELEMETRY_BACKEND", "sqlite").strip().lower()
SQLITE_DB_PATH = Path(os.environ.get("TELEMETRY_SQLITE_PATH", "db/telemetry.sqlite3"))
SQLITE_SCHEMA_PATH = Path(__file__).resolve().parents[1] / "db" / "sqlite_schema.sql"
DB_URL = os.environ.get("DB_URL", "dbname=travelbud_db")
DB_LOG_DIR = Path("db")

# $ per token, set from your model provider's published pricing. These are
# placeholders, update them to match whatever model you actually call.
COST_PER_INPUT_TOKEN = float(os.environ.get("COST_PER_INPUT_TOKEN", "0.000003"))
COST_PER_OUTPUT_TOKEN = float(os.environ.get("COST_PER_OUTPUT_TOKEN", "0.000015"))


def _process_rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _connect_database():
    if TELEMETRY_BACKEND == "sqlite":
        SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(SQLITE_DB_PATH)
        conn.executescript(SQLITE_SCHEMA_PATH.read_text(encoding="utf-8"))
        conn.commit()
        return conn
    if TELEMETRY_BACKEND == "postgres":
        return psycopg2.connect(DB_URL)
    raise ValueError("TELEMETRY_BACKEND must be 'sqlite' or 'postgres'.")


def read_telemetry():
    """Return column names and telemetry rows, newest first."""
    if not USE_DB:
        try:
            with open(DB_LOG_DIR / "telemetry.csv", newline="") as log_file:
                reader = csv.reader(log_file)
                columns = next(reader, [])
                rows = list(reader)
        except FileNotFoundError:
            return [], []
        return columns, list(reversed(rows))

    conn = _connect_database()
    try:
        cur = conn.cursor()
        try:
            cur.execute("SELECT * FROM telemetry ORDER BY id DESC")
            return [column[0] for column in cur.description], cur.fetchall()
        finally:
            cur.close()
    finally:
        conn.close()


def _write_telemetry_row(conn, **row):
    if USE_DB:
        if TELEMETRY_BACKEND not in ("sqlite", "postgres"):
            raise ValueError("TELEMETRY_BACKEND must be 'sqlite' or 'postgres'.")
        cur = conn.cursor()
        try:
            if TELEMETRY_BACKEND == "sqlite":
                query = """
                INSERT INTO telemetry
                    (run_id, q_id, step_number, call_type, tool_name,
                     started_at, finished_at, latency_ms, tokens_in, tokens_out,
                     estimated_cost_usd, rss_mb, outcome, error_type)
                VALUES
                    (:run_id, :q_id, :step_number, :call_type, :tool_name,
                     :started_at, :finished_at, :latency_ms, :tokens_in, :tokens_out,
                     :estimated_cost_usd, :rss_mb, :outcome, :error_type)
                """
                row = {
                    key: value.isoformat() if isinstance(value, datetime) else value
                    for key, value in row.items()
                }
            else:
                query = """
                INSERT INTO telemetry
                    (run_id, q_id, step_number, call_type, tool_name,
                     started_at, finished_at, latency_ms, tokens_in, tokens_out,
                     estimated_cost_usd, rss_mb, outcome, error_type)
                VALUES
                    (%(run_id)s, %(q_id)s, %(step_number)s, %(call_type)s, %(tool_name)s,
                     %(started_at)s, %(finished_at)s, %(latency_ms)s, %(tokens_in)s, %(tokens_out)s,
                     %(estimated_cost_usd)s, %(rss_mb)s, %(outcome)s, %(error_type)s)
                """
            cur.execute(query, row)
            conn.commit()
        finally:
            cur.close()
    else:
        DB_LOG_DIR.mkdir(exist_ok=True)
        log_file = DB_LOG_DIR / "telemetry.csv"
        fieldnames = [
            "run_id", "q_id", "step_number", "call_type", "tool_name",
            "started_at", "finished_at", "latency_ms", "tokens_in", "tokens_out",
            "estimated_cost_usd", "rss_mb", "outcome", "error_type"
        ]
        file_exists = log_file.exists()
        with open(log_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)


def call_with_governance(fn, *, call_type, tool_name, run_id, q_id, step_number, conn=None):
    """Run fn() and log exactly one telemetry row, success or error either way.

    fn must return either:
      - a plain value (for tool calls), or
      - an object with .usage.input_tokens / .usage.output_tokens (for model
        calls, matching the Anthropic/OpenAI SDK response shape).

    Returns whatever fn() returned. Raises whatever fn() raised, after
    logging the error row, so callers still see the failure.
    """
    own_conn = conn is None and USE_DB
    if own_conn:
        conn = _connect_database()

    started_at = datetime.now(timezone.utc)
    start_perf = time.perf_counter()
    tokens_in = tokens_out = None
    outcome = "success"
    error_type = None
    result = None

    try:
        result = fn()
        usage = getattr(result, "usage", None)
        if usage is not None:
            tokens_in = getattr(usage, "input_tokens", None)
            tokens_out = getattr(usage, "output_tokens", None)
        return result
    except Exception as exc:
        outcome = "error"
        error_type = type(exc).__name__
        raise
    finally:
        finished_at = datetime.now(timezone.utc)
        latency_ms = (time.perf_counter() - start_perf) * 1000
        estimated_cost = None
        if tokens_in is not None and tokens_out is not None:
            estimated_cost = tokens_in * COST_PER_INPUT_TOKEN + tokens_out * COST_PER_OUTPUT_TOKEN

        try:
            _write_telemetry_row(
                conn,
                run_id=run_id,
                q_id=q_id,
                step_number=step_number,
                call_type=call_type,
                tool_name=tool_name,
                started_at=started_at,
                finished_at=finished_at,
                latency_ms=latency_ms,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                estimated_cost_usd=estimated_cost,
                rss_mb=_process_rss_mb(),
                outcome=outcome,
                error_type=error_type,
            )
        finally:
            if own_conn:
                conn.close()