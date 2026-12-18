"""Travel tools backed by OpenStreetMap, Google Flights, and IP geolocation."""
from dataclasses import asdict
from datetime import date
import json
import logging
import os
import re
import threading
import time
import urllib.parse
import urllib.request

from fast_flights import FlightQuery, FlightsNotFound, Passengers, create_query
from fast_flights import get_flights as search_flights
from primp import RequestError

logger = logging.getLogger(__name__)

FLIGHT_RESULT_LIMIT = 10

TOOL_SCHEMAS = [
    {
        "name": "get_current_location",
        "description": (
            "Estimate the current city from the machine's public IP address. "
            "Use when the user requests their current location or nearby results, or when "
            "planning flights without a departure city, airport, or known home airport. "
            "IP location is approximate and may not be the user's home; explain the "
            "assumption and allow corrections. If lookup fails, ask for a departure city "
            "or airport instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
    {
        "name": "get_hotels",
        "description": "Find hotel listings in a city. Prices and availability are not included.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, preferably including state or country.",
                },
            },
            "required": ["city"],
        },
    },
    {
        "name": "get_flights",
        "description": (
            "Find one-way economy flights for one or more adults between airports on a departure date. "
            f"Returns at most {FLIGHT_RESULT_LIMIT} results in provider order; "
            "disclose that the selection is limited. "
            "For round trips, call this tool twice independently: outbound from origin to "
            "destination, then return with airports reversed and the same adult count. "
            "Explain that these are separate "
            "one-way searches. When given city names, use the largest or primary commercial "
            "airport serving each city and state the chosen airports. Ensure the return date "
            "is after the outbound date; use an explicit year if the trip crosses years. "
            "If no departure city, airport, or known home airport is provided, first use "
            "get_current_location to estimate a home city, then use its primary airport. "
            "Tell the user this is an approximate assumption and allow them to correct it; "
            "if location lookup fails, ask for the departure city or airport."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "airport1": {
                    "type": "string",
                    "description": (
                        "Departure airport's three-letter IATA code. If the user gives a city, "
                        "default to its largest or primary commercial airport."
                    ),
                },
                "airport2": {
                    "type": "string",
                    "description": (
                        "Arrival airport's three-letter IATA code. If the user gives a city, "
                        "default to its largest or primary commercial airport."
                    ),
                },
                "departure_date": {
                    "type": "string",
                    "description": (
                        "Departure date in YYYY-MM-DD format, or MM-DD if the user omitted the "
                        "year. For MM-DD, the tool uses the next upcoming occurrence."
                    ),
                },
                "adults": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 9,
                    "description": "Number of adults traveling, from 1 to 9. Defaults to 1 if not specified.",
                },
            },
            "required": ["airport1", "airport2", "departure_date"],
        },
    },
    {
        "name": "get_things_to_do",
        "description": "Find tourist attractions, museums, galleries, viewpoints, theme parks, zoos, or aquariums in a city. Operating hours, ticket prices, and availability are not included.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name, preferably including state or country (e.g., 'Minneapolis, MN' or 'Paris, France')."
                },
                "category_tag": {
                    "type": "string",
                    "enum": [
                        "attraction",
                        "museum",
                        "gallery",
                        "viewpoint",
                        "theme_park",
                        "zoo",
                        "aquarium"
                    ],
                    "description": "The specific category of activity to search for. Defaults to 'attraction' for general sightseeing."
                }
            },
            "required": ["city"]
    }
},
{
    "name": "get_restaurants",
    "description": "Find restaurant listings in a city, with optional dietary restriction filtering. Prices and availability are not included.",
    "input_schema": {
        "type": "object",
        "properties": {
            "city": {
                "type": "string",
                "description": "City name, preferably including state or country.",
            },
            "dietary_restrictions": {
                "type": "string",
                "description": "Optional dietary restriction or preference (e.g., 'vegan', 'vegetarian', 'gluten-free', 'halal').",
            },
        },
        "required": ["city"],
    },
}


]

_nominatim_lock = threading.Lock()
_last_nominatim_request = 0.0


def _read_json(url):
    request = urllib.request.Request(
        url, headers={"User-Agent": "TravelBud/0.1 (travel hotel lookup)"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


class LocationLookupError(RuntimeError):
    """The IP location service could not provide a usable city."""


class FlightLookupError(RuntimeError):
    """The flight service could not complete the search."""


class FlightInputError(ValueError):
    """The flight search arguments are invalid."""


def get_current_location() -> dict:
    data = _read_json("https://ipwho.is/")
    if not isinstance(data, dict) or data.get("success") is not True:
        raise LocationLookupError("IP location service could not determine the current location")
    city = data.get("city")
    if not isinstance(city, str) or not city.strip():
        raise LocationLookupError("IP location service did not provide a city")
    result = {
        "city": city.strip(),
        "source": "ipwho.is",
        "note": "Approximate IP-based location; VPNs, proxies, or network routing can make it inaccurate.",
    }
    for field in ("region", "country"):
        value = data.get(field)
        if isinstance(value, str) and value.strip():
            result[field] = value.strip()
    return result


def get_hotels(city: str) -> dict:
    if not isinstance(city, str) or not city.strip():
        raise ValueError("city must be a non-empty string")

    params = urllib.parse.urlencode({
        "q": f"[hotel] in {city.strip()}",
        "format": "jsonv2",
        "addressdetails": 1,
        "limit": 30,
    })
    base = os.environ.get("NOMINATIM_URL", "https://nominatim.openstreetmap.org").rstrip("/")
    global _last_nominatim_request
    with _nominatim_lock:
        delay = 1.0 - (time.monotonic() - _last_nominatim_request)
        if delay > 0:
            time.sleep(delay)
        _last_nominatim_request = time.monotonic()
        places = _read_json(f"{base}/search?{params}")
    if not isinstance(places, list):
        raise ValueError("Nominatim returned an invalid response")
    hotels = []
    for place in places:
        if place.get("category") != "tourism" or place.get("type") != "hotel":
            continue
        hotels.append({
            "name": place.get("name") or "Unnamed hotel",
            "address": place["display_name"],
            "latitude": place["lat"],
            "longitude": place["lon"],
        })
    return {
        "location": city.strip(),
        "hotels": hotels,
        "limit": 30,
        "note": "Search results are limited matches; check each address for its actual location.",
        "source": "OpenStreetMap contributors (https://www.openstreetmap.org/copyright)",
    }


def _parse_departure_date(departure_date: str, today: date | None = None) -> date:
    if not isinstance(departure_date, str):
        raise FlightInputError("departure_date must be YYYY-MM-DD or MM-DD")

    today = today or date.today()
    if re.fullmatch(r"\d{2}-\d{2}", departure_date):
        try:
            month_day = date(2000, int(departure_date[:2]), int(departure_date[3:]))
        except ValueError as exc:
            raise FlightInputError("departure_date must be a valid MM-DD date") from exc

        year = today.year
        while True:
            try:
                parsed_date = date(year, month_day.month, month_day.day)
            except ValueError:
                year += 1
                continue
            if parsed_date >= today:
                return parsed_date
            year += 1

    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", departure_date):
        raise FlightInputError("departure_date must be YYYY-MM-DD or MM-DD")
    try:
        parsed_date = date.fromisoformat(departure_date)
    except ValueError as exc:
        raise FlightInputError("departure_date must be a valid YYYY-MM-DD date") from exc
    if parsed_date < today:
        raise FlightInputError("departure_date must not be in the past")
    return parsed_date


def get_flights(airport1: str, airport2: str, departure_date: str, adults: int = 1) -> dict:
    codes = []
    for airport in (airport1, airport2):
        if not isinstance(airport, str) or not re.fullmatch(r"[A-Za-z]{3}", airport.strip()):
            raise FlightInputError("airport codes must be three-letter IATA codes")
        codes.append(airport.strip().upper())
    parsed_date = _parse_departure_date(departure_date)
    departure_date = parsed_date.isoformat()
    if isinstance(adults, bool) or not isinstance(adults, int) or not 1 <= adults <= 9:
        raise FlightInputError("adults must be an integer between 1 and 9")

    query = create_query(
        flights=[FlightQuery(date=departure_date, from_airport=codes[0], to_airport=codes[1])],
        seat="economy",
        trip="one-way",
        passengers=Passengers(adults=adults),
        currency="USD",
        language="en",
    )
    try:
        flights = search_flights(query)
    except FlightsNotFound as exc:
        raise FlightLookupError("Google Flights could not return flight results for this search") from exc
    except RequestError as exc:
        raise FlightLookupError(f"Could not reach Google Flights: {exc}") from exc
    except AttributeError as exc:
        traceback = exc.__traceback__
        while traceback and traceback.tb_next:
            traceback = traceback.tb_next
        if not (
            exc.name == "text"
            and exc.obj is None
            and traceback is not None
            and traceback.tb_frame.f_globals.get("__name__") == "fast_flights.parser"
            and traceback.tb_frame.f_code.co_name == "parse"
        ):
            raise
        logger.exception("Google Flights response did not contain the expected flight data")
        raise FlightLookupError(
            "Google Flights returned an unexpected response; flight results are temporarily unavailable."
        ) from exc
    return {
        "departure_airport": codes[0],
        "arrival_airport": codes[1],
        "departure_date": departure_date,
        "trip": "one-way",
        "seat": "economy",
        "passengers": {"adults": adults},
        "currency": "USD",
        "flights": [asdict(flight) for flight in flights[:FLIGHT_RESULT_LIMIT]],
        "limit": FLIGHT_RESULT_LIMIT,
        "total_results": len(flights),
        "source": "Google Flights via fast-flights",
        "note": (
            f"Results are limited to the first {FLIGHT_RESULT_LIMIT} returned by Google Flights and may not include "
            "all available flights. Fares and availability can change; an itinerary may not include a price."
        ),
    }

def get_things_to_do(city: str, category_tag: str = "attraction") -> dict:
    """
    Finds things to do in a given city using OpenStreetMap's Nominatim API
    with zero external dependencies.
    """
    if not isinstance(city, str) or not city.strip():
        raise ValueError("city must be a non-empty string")

    tag = category_tag.strip().lower()
    allowed_types = {"attraction", "museum", "gallery", "viewpoint", "theme_park", "zoo", "aquarium"}
    if tag not in allowed_types:
        tag = "attraction"

    params = urllib.parse.urlencode({
        "q": f"[{tag}] in {city.strip()}",
        "format": "jsonv2",
        "addressdetails": 1,
        "limit": 30,
    })
    base = os.environ.get("NOMINATIM_URL", "https://nominatim.openstreetmap.org").rstrip("/")

    global _last_nominatim_request
    with _nominatim_lock:
        delay = 1.0 - (time.monotonic() - _last_nominatim_request)
        if delay > 0:
            time.sleep(delay)
        _last_nominatim_request = time.monotonic()
        places = _read_json(f"{base}/search?{params}")

    if not isinstance(places, list):
        raise ValueError("Nominatim returned an invalid response")

    activities = []
    for place in places:
        if place.get("category") != "tourism" or place.get("type") != tag:
            continue
        activities.append({
            "name": place.get("name") or f"Unnamed {tag}",
            "type": place.get("type"),
            "address": place["display_name"],
            "latitude": place["lat"],
            "longitude": place["lon"],
        })

    return {
        "location": city.strip(),
        "category": tag,
        "things_to_do": activities,
        "limit": 30,
        "note": "Search results are limited matches; check each address for its actual location.",
        "source": "OpenStreetMap contributors (https://openstreetmap.org)",
    }

def get_restaurants(city: str, dietary_restrictions: str | None = None) -> dict:
    if not isinstance(city, str) or not city.strip():
        raise ValueError("city must be a non-empty string")

    clean_city = city.strip()
    clean_diet = (dietary_restrictions or "").strip()

    query = f"{clean_diet} [restaurant] in {clean_city}" if clean_diet else f"[restaurant] in {clean_city}"

    params = urllib.parse.urlencode({
        "q": query,
        "format": "jsonv2",
        "addressdetails": 1,
        "extratags": 1,
        "limit": 30,
    })
    base = os.environ.get("NOMINATIM_URL", "https://nominatim.openstreetmap.org").rstrip("/")

    global _last_nominatim_request
    with _nominatim_lock:
        delay = 1.0 - (time.monotonic() - _last_nominatim_request)
        if delay > 0:
            time.sleep(delay)
        _last_nominatim_request = time.monotonic()
        places = _read_json(f"{base}/search?{params}")

    if not isinstance(places, list):
        raise ValueError("Nominatim returned an invalid response")

    allowed_types = {"restaurant", "cafe", "fast_food", "bar", "pub", "food_court"}
    restaurants = []

    for place in places:
        if place.get("category") != "amenity" or place.get("type") not in allowed_types:
            continue

        extratags = place.get("extratags") or {}
        diet_tags = {
            k.replace("diet:", ""): v
            for k, v in extratags.items()
            if k.startswith("diet:")
        }

        restaurants.append({
            "name": place.get("name") or "Unnamed restaurant",
            "type": place.get("type"),
            "cuisine": extratags.get("cuisine"),
            "dietary_options": diet_tags or None,
            "address": place["display_name"],
            "latitude": place["lat"],
            "longitude": place["lon"],
        })

    return {
        "location": clean_city,
        "dietary_restrictions": clean_diet or None,
        "restaurants": restaurants,
        "limit": 30,
        "note": "Search results are limited matches; check each address and confirm dietary accommodations directly with the venue.",
        "source": "OpenStreetMap contributors (https://www.openstreetmap.org/copyright)",
    }

TOOL_FUNCTIONS = {
    "get_current_location": get_current_location,
    "get_hotels": get_hotels,
    "get_flights": get_flights,
    "get_things_to_do": get_things_to_do,
    "get_restaurants": get_restaurants,
}
