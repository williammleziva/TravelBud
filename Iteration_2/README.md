# TravelBud

TravelBud is a travel assistant that looks up hotel listings and flights,
with model and tool-call telemetry.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```powershell
cd Iteration_2
uv sync
Copy-Item .env.example .env
```

In `.env`, configure `MODEL_MODE` and the credentials and model for your
selected provider (`ANTHROPIC_API_KEY` and `FINAL_PROJECT_MODEL` for `quality`,
or `HUGGINGFACEHUB_API_TOKEN` and `HF_MODEL` for `cheap`).

## Usage

### Web chat

Start the local web interface:

```powershell
uv run python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in a browser. TravelBud
can ask follow-up questions when it needs information such as a departure
date or destination; reply in the same chat and it will continue with the
conversation context. Use **New conversation** to clear the current chat.
Conversation history is held in server memory and is cleared when the server
restarts. The page, reusable chat components, and static assets live in `ui/`;
`app.py` keeps the routes and conversation context management.

### Command line

```powershell
uv run python main.py "Find hotels in Minneapolis, Minnesota"
uv run python main.py "Find hotels near my current location"
uv run python main.py "Find flights from MSP to JFK on 2027-06-15"
```

- `get_current_location()` estimates the city from the public IP of the
  machine running TravelBud using [ipwho.is](https://ipwhois.io/documentation).
  It runs when you request your location or nearby results, or when planning
  flights without a departure city, airport, or known home airport. The service
  receives that machine's IP address, and the estimated city is sent to the
  configured model provider and, for hotel or activity searches, to Nominatim.
  For flights, TravelBud assumes the largest or primary commercial airport
  serving the estimated city. IP location does not establish your actual home
  airport, and VPNs, proxies, and remote hosts may make it inaccurate; provide
  a different city or airport to override the assumption. If the lookup fails,
  TravelBud asks for a departure city or airport.
- `get_hotels(city)` searches OpenStreetMap for up to 30 matching hotel
  listings. Results are a limited selection, not a complete list or a
  guaranteed city-boundary search; check each address. Prices and availability
  are not included. Include a state or country to disambiguate a city.
- `get_flights(airport1, airport2, departure_date, adults=1)` searches Google Flights
  via [fast-flights](https://github.com/AWeirdDev/flights) for one-way economy
  flights for 1 to 9 adults, defaulting to one. If a date omits its year,
  TravelBud uses the next upcoming occurrence. Round trips are searched as two
  separate one-way legs, with the airports reversed and the same passenger count
  for the return. Prices are requested in USD and may be absent; fares and
  availability can change. This unofficial scraper can stop working if Google
  changes its site.

Hotel data is from [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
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


