import json
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from agent import loop
from agent import tools


class ToolTests(unittest.TestCase):
    def test_get_current_location(self):
        response = {
            "success": True,
            "city": "Minneapolis",
            "region": "Minnesota",
            "country": "United States",
        }
        with patch.object(tools, "_read_json", return_value=response):
            result = tools.get_current_location()

        self.assertEqual(result["city"], "Minneapolis")
        self.assertEqual(result["region"], "Minnesota")
        self.assertEqual(result["source"], "ipwho.is")

    def test_get_hotels_filters_nominatim_results(self):
        places = [
            {
                "category": "tourism", "type": "hotel", "name": "Test Hotel",
                "display_name": "1 Main St", "lat": "44.0", "lon": "-93.0",
            },
            {
                "category": "amenity", "type": "restaurant", "name": "Cafe",
                "display_name": "2 Main St", "lat": "44.1", "lon": "-93.1",
            },
        ]
        with patch.object(tools, "_read_json", return_value=places), \
             patch.object(tools.time, "sleep", return_value=None):
            result = tools.get_hotels("Minneapolis")

        self.assertEqual(len(result["hotels"]), 1)
        self.assertEqual(result["hotels"][0]["name"], "Test Hotel")
        self.assertEqual(result["location"], "Minneapolis")

    def test_hotel_amenity_limitations_reach_model(self):
        places = [{
            "category": "tourism", "type": "hotel", "name": "Test Hotel",
            "display_name": "1 Main St", "lat": "44.0", "lon": "-93.0",
        }]
        tool_call = SimpleNamespace(
            type="tool_use", id="hotel-1", name="get_hotels",
            input={"city": "Denver"},
        )
        responses = [
            SimpleNamespace(content=[tool_call]),
            SimpleNamespace(content=[SimpleNamespace(type="text", text="Confirm amenities with the hotel.")]),
        ]
        model_calls = []

        def fake_model(messages, schemas, system_prompt):
            model_calls.append((list(messages), system_prompt))
            return responses.pop(0)

        with patch.object(tools, "_read_json", return_value=places), \
             patch.object(tools.time, "sleep", return_value=None), \
             patch.object(loop, "call_model", side_effect=fake_model), \
             patch.object(loop, "call_with_governance", side_effect=lambda fn, **kwargs: fn()):
            answer = loop.run_query(None, "Find hotels with breakfast in Denver.")

        self.assertEqual(answer, "Confirm amenities with the hotel.")
        hotel_result = json.loads(model_calls[1][0][-1]["content"][0]["content"])
        self.assertEqual(hotel_result["hotels"][0]["name"], "Test Hotel")
        self.assertIn("Amenities, prices, and availability are not provided", hotel_result["note"])
        self.assertIn("Saved preferences are not evidence", model_calls[1][1])

    def test_get_flights_builds_query_and_limits_results(self):
        @dataclass
        class FakeFlight:
            name: str
            price: str

        flights = [FakeFlight(name=f"Flight {index}", price="100") for index in range(12)]
        with patch.object(tools, "create_query", return_value="query") as create_query, \
             patch.object(tools, "search_flights", return_value=flights):
            result = tools.get_flights("MSP", "jfk", "2027-06-15", adults=2)

        create_query.assert_called_once()
        self.assertEqual(result["departure_airport"], "MSP")
        self.assertEqual(result["arrival_airport"], "JFK")
        self.assertEqual(result["passengers"]["adults"], 2)
        self.assertEqual(len(result["flights"]), tools.FLIGHT_RESULT_LIMIT)

    def test_get_things_to_do_filters_category(self):
        places = [
            {
                "category": "tourism", "type": "museum", "name": "Art Museum",
                "display_name": "Museum St", "lat": "44", "lon": "-93",
            },
        ]
        with patch.object(tools, "_read_json", return_value=places), \
             patch.object(tools.time, "sleep", return_value=None):
            result = tools.get_things_to_do("Minneapolis", "museum")

        self.assertEqual(result["category"], "museum")
        self.assertEqual(result["things_to_do"][0]["name"], "Art Museum")

    def test_get_restaurants_includes_dietary_options(self):
        places = [
            {
                "category": "amenity", "type": "restaurant", "name": "Green Cafe",
                "display_name": "3 Main St", "lat": "44", "lon": "-93",
                "extratags": {"cuisine": "vegetarian", "diet:vegetarian": "yes"},
            },
        ]
        with patch.object(tools, "_read_json", return_value=places), \
             patch.object(tools.time, "sleep", return_value=None):
            result = tools.get_restaurants("Minneapolis", "vegetarian")

        self.assertEqual(result["dietary_restrictions"], "vegetarian")
        self.assertEqual(result["restaurants"][0]["dietary_options"], {"vegetarian": "yes"})

    def test_all_tool_schemas_and_functions_are_registered(self):
        schema_names = {schema["name"] for schema in tools.TOOL_SCHEMAS}
        self.assertEqual(schema_names, set(tools.TOOL_FUNCTIONS))
        self.assertEqual(len(schema_names), 5)


if __name__ == "__main__":
    unittest.main()
