import json
import sqlite3
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

from fast_flights import FlightsNotFound
from fast_flights.parser import _parse_time, parse, parse_js

import app
from agent import governance, loop, tools
from agent.llm import _messages_for_hf


@dataclass
class Flight:
    name: str


class FlightResultsTests(unittest.TestCase):
    def search(self):
        return tools.get_flights("CNS", "ORD", "2099-12-01")

    def test_empty_results_are_distinct_from_service_failure(self):
        with patch.object(tools, "search_flights", return_value=[]):
            result = self.search()
        self.assertEqual(result["flights"], [])
        self.assertEqual(result["total_results"], 0)
        self.assertIn("No flights were returned", result["note"])
        self.assertIn("does not confirm", result["note"])

    def test_successful_results_are_preserved_and_limited(self):
        flights = [Flight(name=str(number)) for number in range(12)]
        with patch.object(tools, "search_flights", return_value=flights):
            result = self.search()
        self.assertEqual(result["flights"], [{"name": str(number)} for number in range(10)])
        self.assertEqual(result["total_results"], 12)

    def test_provider_error_is_not_treated_as_an_empty_result(self):
        with patch.object(tools, "search_flights", side_effect=FlightsNotFound("error response")):
            with self.assertRaises(tools.FlightLookupError):
                self.search()

    def test_parser_type_error_is_reported_as_unavailable(self):
        payload = [None] * 8
        payload[3] = [[[None, None]]]
        payload[7] = [None, [[], []]]

        def malformed_response(query):
            return parse_js("data:" + json.dumps(payload) + ",")

        with patch.object(tools, "search_flights", side_effect=malformed_response):
            with self.assertRaisesRegex(tools.FlightLookupError, "temporarily unavailable"):
                self.search()

    def test_unrelated_type_error_is_not_hidden(self):
        with patch.object(tools, "search_flights", side_effect=TypeError("unrelated")):
            with self.assertRaisesRegex(TypeError, "unrelated"):
                self.search()

    def test_parser_helper_type_error_is_reported_as_unavailable(self):
        with patch.object(tools, "search_flights", side_effect=lambda query: _parse_time(1)):
            with self.assertRaisesRegex(tools.FlightLookupError, "temporarily unavailable"):
                self.search()

    def test_unparseable_response_can_reach_chat_as_service_error(self):
        requests = []
        payload = [None] * 8
        payload[3] = [[[None, None]]]
        payload[7] = [None, [[], []]]
        searches = iter(["missing script", "malformed data"])

        def malformed_response(query):
            if next(searches) == "missing script":
                return parse("<html></html>")
            return parse_js("data:" + json.dumps(payload) + ",")

        def telemetry_connection():
            conn = sqlite3.connect(":memory:")
            conn.executescript(governance.SQLITE_SCHEMA_PATH.read_text(encoding="utf-8"))
            return conn

        def model(messages, schemas, system_prompt):
            requests.append(messages)
            if len(requests) == 1:
                return SimpleNamespace(content=[
                    SimpleNamespace(
                        type="tool_use", id=f"flight-{number}", name="get_flights",
                        input={"airport1": "CNS", "airport2": "ORD", "departure_date": "2099-12-01"},
                    )
                    for number in (1, 2)
                ])
            results = messages[-1]["content"]
            self.assertEqual(len(results), 2)
            for result, hf_message in zip(results, _messages_for_hf(messages)[-2:]):
                self.assertTrue(result["is_error"])
                self.assertIn("temporarily unavailable", json.loads(result["content"])["error"])
                self.assertEqual(hf_message["content"], result["content"])
            return SimpleNamespace(content=[SimpleNamespace(
                type="text", text="Flight results are temporarily unavailable."
            )])

        with patch.object(tools, "search_flights", side_effect=malformed_response), \
             patch.object(loop, "call_model", side_effect=model), \
             patch.object(governance, "USE_DB", True), \
             patch.object(governance, "TELEMETRY_BACKEND", "sqlite"), \
             patch.object(governance, "_connect_database", side_effect=telemetry_connection), \
             self.assertLogs("agent.tools", level="ERROR"):
            with app.app.test_client() as client:
                response = client.post(
                    "/ask", data={"question": "Flights from Cairns to Chicago"},
                    follow_redirects=True,
                )
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Flight results are temporarily unavailable.", response.data)


if __name__ == "__main__":
    unittest.main()
