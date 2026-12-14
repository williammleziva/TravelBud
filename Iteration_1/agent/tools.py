"""Travel tools backed by OpenStreetMap, Google Flights, and IP geolocation."""
from dataclasses import asdict
from datetime import date
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request

from fast_flights import FlightQuery, FlightsNotFound, Passengers, create_query
from fast_flights import get_flights as search_flights
from primp import RequestError

TOOL_SCHEMAS = [
    {
        "name": "get_current_location",
        "description": (
            "Estimate the current city from the machine's public IP address. "
            "Use only when the user requests their current location or nearby results."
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
        "description": "Find one-way economy flights for one adult between airports on a departure date.",
        "input_schema": {
            "type": "object",
            "properties": {
                "airport1": {
                    "type": "string",
                    "description": "Departure airport's three-letter IATA code.",
                },
                "airport2": {
                    "type": "string",
                    "description": "Arrival airport's three-letter IATA code.",
                },
                "departure_date": {
                    "type": "string",
                    "description": "Departure date in YYYY-MM-DD format.",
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


def get_flights(airport1: str, airport2: str, departure_date: str) -> dict:
    codes = []
    for airport in (airport1, airport2):
        if not isinstance(airport, str) or not re.fullmatch(r"[A-Za-z]{3}", airport.strip()):
            raise FlightInputError("airport codes must be three-letter IATA codes")
        codes.append(airport.strip().upper())
    if not isinstance(departure_date, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", departure_date):
        raise FlightInputError("departure_date must be a date in YYYY-MM-DD format")
    try:
        parsed_date = date.fromisoformat(departure_date)
    except ValueError as exc:
        raise FlightInputError("departure_date must be a valid date in YYYY-MM-DD format") from exc
    if parsed_date < date.today():
        raise FlightInputError("departure_date must not be in the past")

    query = create_query(
        flights=[FlightQuery(date=departure_date, from_airport=codes[0], to_airport=codes[1])],
        seat="economy",
        trip="one-way",
        passengers=Passengers(adults=1),
        currency="USD",
        language="en",
    )
    try:
        flights = search_flights(query)
    except FlightsNotFound as exc:
        raise FlightLookupError("Google Flights could not return flight results for this search") from exc
    except RequestError as exc:
        raise FlightLookupError(f"Could not reach Google Flights: {exc}") from exc
    return {
        "departure_airport": codes[0],
        "arrival_airport": codes[1],
        "departure_date": departure_date,
        "trip": "one-way",
        "seat": "economy",
        "passengers": {"adults": 1},
        "currency": "USD",
        "flights": [asdict(flight) for flight in flights],
        "source": "Google Flights via fast-flights",
        "note": "Fares and availability can change; an itinerary may not include a price.",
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



TOOL_FUNCTIONS = {
    "get_current_location": get_current_location,
    "get_hotels": get_hotels,
    "get_flights": get_flights,
    "get_things_to_do": get_things_to_do,
}
