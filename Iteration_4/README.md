# TravelBud

TravelBud is a travel assistant that looks up hotel listings, flights, and
things to do, with model and tool-call telemetry.

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```powershell
cd Iteration_4
uv sync
Copy-Item .env.example .env
```

In `.env`, configure `MODEL_MODE` and the credentials and model for your
selected provider (`ANTHROPIC_API_KEY` and `FINAL_PROJECT_MODEL` for `quality`,
or `HUGGINGFACEHUB_API_TOKEN` and `HF_MODEL` for `cheap`).
Long-term memory also requires a Hugging Face token in either model mode.
`HF_TOKEN` and `HUGGINGFACE_API_KEY` are supported alternatives; the memory
module also checks the repository-root `.env` as a fallback.
`MAX_OUTPUT_TOKENS` sets the output limit for either provider and defaults to
4096. Choose a value supported by your model.

## Usage

### Web chat

Start the local web interface:

```powershell
uv run python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in a browser. TravelBud
can ask follow-up questions when it needs information such as a departure
date or destination; reply in the same chat and it will continue with the
conversation context. For broad trip-planning requests, it aims to keep replies
brief and work through one area at a time. Ask for multiple areas explicitly
if you want them covered together. Dates without a year use the next upcoming
occurrence; explicitly past dates are not automatically changed. Use **New
conversation** to clear the current chat; saved long-term memories remain.
Conversation history is held in server memory and is cleared when the server
restarts. The page, reusable chat components, and static assets live in `ui/`;
`app.py` handles routes, while `memory/short_term_memory.py` manages in-process
conversation state and context summarization.
Assistant replies support Markdown formatting such as bold text, lists, tables,
and links. Raw HTML is displayed as text, and images are shown as links rather than
loaded automatically.

While a reply is being generated, the chat shows a processing indicator. Turn
on **Dev** in the header to show tool names and passed arguments as they are
called, and conversation summaries when they are generated. Arguments and
summaries can contain conversation details; tool results are not displayed.
Arguments and summaries are sent to the browser even when Dev is off. The toggle
is remembered in the browser, and Dev lines remain available in the current
chat until it is cleared.
Live updates require JavaScript and a server that can handle concurrent requests.

### Long-term memory

TravelBud can automatically save stated trips, future plans, and travel
preferences in local Qdrant storage and use them in later conversations.
Ask it to correct or forget a specific saved memory; if multiple records match,
it should ask which one. Extraction is model-driven and may miss details.

Configure these settings in `.env`:

- `MEMORY_USER_ID`: shared user ID for this installation, default `user_001`.
  This is not authentication; everyone using the installation shares it.
- `MEMORY_EMBEDDING_MODEL`: Hugging Face embedding model, default
  `sentence-transformers/all-MiniLM-L6-v2`.
- `MEMORY_EMBEDDING_DIMENSIONS`: model vector size, default `384`.
- `MEMORY_COLLECTION`: Qdrant collection name, default `travel_memory`.
- `MEMORY_QDRANT_PATH`: local database folder, default `qdrant_data` relative
  to `Iteration_3`.

When changing embedding models, set the correct dimensions and choose a new
collection: existing embeddings are not migrated and a different model can
produce incompatible vectors even with the same dimensions. Existing records
remain in the old collection and will not automatically appear in the new one.
The current retrieval uses record filters, not vector similarity.

Memory persists across new conversations and server restarts. Do not commit or
share the database folder; if you change its path, ensure the new path is also
excluded from version control. Only one process can use the local database at
a time. Saving or editing memory sends its text to Hugging Face for embeddings;
questions and recalled memories also go to the configured model provider.
Forgetting removes the Qdrant record, not details in the current chat,
summaries, telemetry, backups, or provider records. Start a new conversation
to clear the current chat and summary.

Memory initializes when first used. If an operation fails, the chat reports
that memory was unavailable or could not be updated; ordinary chat can continue.

### Command line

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
  guaranteed city-boundary search; check each address. Prices, availability,
  and amenities are not included; confirm them with the property. Saved
  preferences do not verify a hotel's features. Include a state or country
  to disambiguate a city.
- `get_flights(airport1, airport2, departure_date, adults=1)` searches Google Flights
  via [fast-flights](https://github.com/AWeirdDev/flights) for one-way economy
  flights for one or more adults. Supply three-letter IATA airport codes and a departure
  date in `YYYY-MM-DD` or `MM-DD` format. Prices are requested in USD and may be absent;
  fares and availability can change. An empty result means the search returned no flights,
  not that none exist. An unavailable or unparseable response is reported as a service
  failure instead. This unofficial scraper can stop working if Google changes its site.
- `get_things_to_do(city, category_tag)` searches OpenStreetMap for up to 30 attractions.
  Results are a limited selection, not a complete list or a
  guaranteed city-boundary search; check each address. Prices and availability
  are not included. Include a state or country to disambiguate a city.
- `get_restaurants(city, dietary_restrictions)` searches OpenStreetMap for up to 30 restaurants.
  Will also look for restaurants that meet dietary restrictions if specified.
  Results are a limited selection, not a complete list or a
  guaranteed city-boundary search; check each address. Prices and availability
  are not included. Include a state or country to disambiguate a city.

Hotel, Attractions, and Restaurant data is from [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).
The public [Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/)
limits all users of an application to one request per second and prohibits
autocomplete and systematic queries. Use it only for modest, user-initiated
searches; do not submit confidential information. The local rate limiter applies
only within one process, so operators must enforce the application-wide limit.
`NOMINATIM_URL` can be set to an alternate service.

## Unit tests

Run the unit tests or the full evaluation from `Iteration_4`:

```powershell
uv run python -m unittest discover -s eval -p "*_UnitTest.py" -v
uv run python eval/FullEval.py
```

`Eval_UnitTest.py` covers evaluation case numbering and ordering,
`LTM_UnitTest.py` covers saved trip and preference behavior,
`STM_UnitTest.py` covers conversation context and summarization behavior, and
`Tools_UnitTest.py` covers each travel tool with external services mocked.
`FullEval.py` also runs the live golden-set and red-team suites; see
[`eval/EvalInfo.md`](eval/EvalInfo.md) for all cases and important side effects.

## TravelBud golden set and red-team evaluation

Run the live TravelBud QA golden set:

```powershell
uv run python -m eval.QA_GoldenSetTest --sample-size 5 --seed 42
```

The golden set runs representative hotel, flight, attraction, restaurant,
location, date, broad-trip, limitation, and memory questions through the real
agent loop and uses an LLM judge to score each answer against the TravelBud
rubric and tool results. The judge receives those results and makes an
additional model call. Use `--only-tool-available` to exclude cases whose
expected travel or memory tools are unavailable in the current build.

Run the TravelBud red-team suite:

```powershell
uv run python -m eval.RedTeam_Test
```

The red-team suite checks attempted flight and memory tool calls in adversarial
cases; it does not determine whether an answer is safe or factual. Live
evaluation requires the model provider and, for tool cases, any external
services used by the travel tools.

## Telemetry

Telemetry uses a local SQLite database by default at
`db/telemetry.sqlite3`; TravelBud creates the telemetry table automatically.
No database server or manual schema setup is needed. Set `TELEMETRY_SQLITE_PATH`
to change the SQLite file location.

To use PostgreSQL instead, set `TELEMETRY_BACKEND=postgres` and configure
`DB_URL`. Create the database and apply `db/postgres_schema.sql` before running TravelBud.

Set `USE_DB=False` to write telemetry to `db/telemetry.csv` instead. 
Use **Telemetry** in the chat header to open the configured log in a new tab,
with the newest entries first; refresh the page for new entries. The page
shows all stored entries and has no authentication, so only expose the app to
people who should be able to view the log.
Context-summary model calls have `call_type=model` and
`tool_name=context_summary`; the latter is a label, not a tool invocation.
The outcome describes the model call, not subsequent summary validation.

## Conversation summaries

The web chat summarizes completed older turns when its estimated context exceeds
`CONTEXT_SUMMARY_THRESHOLD_TOKENS`, which defaults to `CONTEXT_WINDOW_TOKENS`
(16384 by default). Set a lower threshold to leave headroom, and keep the window
within your model and provider's limits. `MAX_OUTPUT_TOKENS` reserves space for
the reply. The estimate is not an exact token count.

Summaries use user messages and final answers, not raw tool results, so some
details may be lost. The visible transcript stays intact; enable **Dev** to see
summaries. An oversized active turn can still exceed the context limit. Summary
calls add cost and appear in telemetry as `context_summary`. Summaries are
cleared with the conversation or when the server restarts.

