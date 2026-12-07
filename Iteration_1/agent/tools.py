"""Travel tools backed by OpenStreetMap, Aviationstack, and IP geolocation."""
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request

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
        "description": "Find current flights between airports. Fares and booking availability are not included.",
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
            },
            "required": ["airport1", "airport2"],
        },
    },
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


def get_flights(airport1: str, airport2: str) -> dict:
    
    return {
        "flights": "SAMPLE"
    }


TOOL_FUNCTIONS = {
    "get_current_location": get_current_location,
    "get_hotels": get_hotels,
    "get_flights": get_flights,
}
