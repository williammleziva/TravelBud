import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import app
from agent import governance


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.client = app.app.test_client()

    def test_chat_links_to_telemetry_in_new_tab(self):
        response = self.client.get("/")
        self.assertIn(b'href="/telemetry" target="_blank" rel="noopener noreferrer"', response.data)

    def test_sqlite_log_shows_newest_entries_and_escapes_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "telemetry.sqlite3"
            with patch.object(governance, "USE_DB", True), \
                 patch.object(governance, "TELEMETRY_BACKEND", "sqlite"), \
                 patch.object(governance, "SQLITE_DB_PATH", path):
                conn = governance._connect_database()
                try:
                    self.assertIn(b"No telemetry entries yet.", self.client.get("/telemetry").data)
                    for run_id in ("older", "<script>newer</script>"):
                        conn.execute(
                            "INSERT INTO telemetry (run_id, step_number, call_type, started_at, "
                            "finished_at, latency_ms, outcome) VALUES (?, 1, 'tool', 'start', "
                            "'finish', 1, 'success')", (run_id,)
                        )
                    conn.commit()
                finally:
                    conn.close()
                response = self.client.get("/telemetry")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["Cache-Control"], "no-store")
        self.assertIn(b"run_id", response.data)
        self.assertIn(b"&lt;script&gt;newer&lt;/script&gt;", response.data)
        self.assertLess(response.data.index(b"newer"), response.data.index(b"older"))
        self.assertNotIn(b"<script>newer</script>", response.data)

    def test_csv_and_empty_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(governance, "USE_DB", False), \
                 patch.object(governance, "DB_LOG_DIR", Path(directory)):
                self.assertIn(b"No telemetry entries yet.", self.client.get("/telemetry").data)
                with open(Path(directory) / "telemetry.csv", "w", newline="") as log:
                    csv.writer(log).writerows([["run_id", "outcome"], ["first", "success"], ["last", "error"]])
                response = self.client.get("/telemetry")
        self.assertEqual(response.status_code, 200)
        self.assertLess(response.data.index(b"<td>last</td>"), response.data.index(b"<td>first</td>"))

    def test_postgres_log_uses_configured_connection_and_closes_it(self):
        conn = MagicMock()
        cursor = conn.cursor.return_value
        cursor.description = [("id",), ("run_id",)]
        cursor.fetchall.return_value = [(2, "postgres-run")]
        with patch.object(governance, "USE_DB", True), \
             patch.object(governance, "TELEMETRY_BACKEND", "postgres"), \
             patch.object(governance.psycopg2, "connect", return_value=conn):
            response = self.client.get("/telemetry")
        self.assertIn(b"postgres-run", response.data)
        cursor.execute.assert_called_once_with("SELECT * FROM telemetry ORDER BY id DESC")
        cursor.close.assert_called_once()
        conn.close.assert_called_once()

    def test_database_failure_is_visible(self):
        with patch.object(app, "read_telemetry", side_effect=sqlite3.OperationalError("private detail")), \
             self.assertLogs(app.app.logger, level="ERROR"):
            response = self.client.get("/telemetry")
        self.assertEqual(response.status_code, 500)
        self.assertIn(b"Could not read the telemetry log.", response.data)
        self.assertNotIn(b"private detail", response.data)


if __name__ == "__main__":
    unittest.main()
