# TravelBud

TravelBud is a travel assistant that looks up hotel listings and flights,
with model and tool-call telemetry.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```powershell
cd Iteration_1
uv sync
Copy-Item .env.example .env
```

In `.env`, configure `MODEL_MODE` and the credentials and model for your
selected provider (`ANTHROPIC_API_KEY` and `FINAL_PROJECT_MODEL` for `quality`,
or `HUGGINGFACEHUB_API_TOKEN` and `HF_MODEL` for `cheap`).

## Usage

```powershell
uv run python main.py "Find hotels in Minneapolis, Minnesota"
uv run python main.py "Find hotels near my current location"
uv run python main.py "Find flights from MSP to JFK on 2027-06-15"
```

- `get_current_location()` estimates the city from the public IP of the
  machine running TravelBud using [ipwho.is](https://ipwhois.io/documentation).
  It runs when you request your location or nearby results. The service receives
  that machine's IP address, and the estimated city is sent to the configured
  model provider and, for hotel searches, to Nominatim. VPNs, proxies, and remote
  hosts may produce an inaccurate location; provide a city if the estimate is
  wrong. Flight searches still require airport IATA codes.
- `get_hotels(city)` searches OpenStreetMap for up to 30 matching hotel
  listings. Results are a limited selection, not a complete list or a
  guaranteed city-boundary search; check each address. Prices and availability
  are not included. Include a state or country to disambiguate a city.
- `get_flights(airport1, airport2, departure_date)` searches Google Flights
  via [fast-flights](https://github.com/AWeirdDev/flights) for one-way economy
  flights for one adult. Supply three-letter IATA airport codes and a departure
  date in `YYYY-MM-DD` format. Prices are requested in USD and may be absent;
  fares and availability can change. This unofficial scraper can stop working
  if Google changes its site.
- `get_things_to_do(city, category_attraction)` searches OpenStreetMap for up to 30 attractions. 
  Results are a limited selection, not a complete list or a
  guaranteed city-boundary search; check each address. Prices and availability
  are not included. Include a state or country to disambiguate a city.

Hotel and Attractions data is from [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
The public [Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/)
limits all users of an application to one request per second and prohibits
autocomplete and systematic queries. Use it only for modest, user-initiated
searches; do not submit confidential information. The local rate limiter applies
only within one process, so operators must enforce the application-wide limit.
`NOMINATIM_URL` can be set to an alternate service.

## Telemetry

`USE_DB=False` writes telemetry to `db/telemetry.csv` relative to the working
directory. Set `USE_DB=True` and `DB_URL` to use PostgreSQL after applying
`db/schema.sql`. Configure the token cost settings for your model provider.


