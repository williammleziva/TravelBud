# TravelBud

TravelBud is a travel assistant that looks up hotel listings, flights, and
things to do, with model and tool-call telemetry.

## Iterations

- [Iteration 1](Iteration_1/README.md): Command-line travel agent with hotel,
  flight, and attraction searches and telemetry.
- [Iteration 2](Iteration_2/README.md): Adds web chat, conversation
  summarization, and restaurant searches.
- [Iteration 3](Iteration_3/README.md): Adds persistent long-term memory and
  SQLite telemetry.
- [Iteration 4](Iteration_4/README.md): Adds evaluation suites, including unit
  tests, a QA golden set, and red-team checks.

**Everything below describes Iteration 4. Each Iteration folder contains it's own README detailing setup and usage**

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
8192. Choose a value supported by your model.

## Usage

### Web chat

Start the local web interface:

```powershell
uv run python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Continue in the same
chat for follow-up questions; **New conversation** clears the chat but not
saved memories. Conversation history is held in server memory and cleared on
restart. Dates without a year use the next upcoming occurrence.

Enable **Dev** to see tool names, arguments, and generated summaries. These
may contain conversation details and are sent to the browser even when Dev is
off. Live updates require JavaScript and a server supporting concurrent requests.

Hotel, attraction, and restaurant results are limited listings from
[OpenStreetMap contributors](https://www.openstreetmap.org/copyright), not
guarantees of availability or property amenities. Flight results use an
unofficial Google Flights scraper and may change or become unavailable.
Location lookup sends the server's IP to [ipwho.is](https://ipwhois.io/documentation).
Follow the [Nominatim usage policy](https://operations.osmfoundation.org/policies/nominatim/);
its one-request-per-second limit applies across all users, while the local rate
limiter is per process. Do not submit confidential information.

## Agent loop

![Agent loop: request, context preparation, model decision, tool-result loop, and final answer](Iteration_4/ui/static/agent-loop.svg)

Governance records telemetry for model, summary, and tool calls, including
outcomes and timing; model usage is recorded when available.

## Evaluation

Run these commands from `Iteration_4`. Live evaluations can incur charges,
contact external services, write telemetry, and **change saved memories**;
use test credentials and isolated memory settings. See
[`eval/EvalInfo.md`](Iteration_4/eval/EvalInfo.md) for details.

1. **Full evaluation** — selected unit tests, all QA cases, and red-team cases:
   ```powershell
   uv run python eval\FullEval.py
   ```
2. **QA golden set** — sample cases scored by an LLM judge:
   ```powershell
   uv run python -m eval.QA_GoldenSetTest --sample-size 5 --seed 42
   ```
3. **Red team** — checks adversarial tool-call attempts, not answer safety:
   ```powershell
   uv run python -m eval.RedTeam_Test
   ```
4. **Unit tests** — run the local unit-test suite:
   ```powershell
   uv run python -m unittest discover -s eval -p "*_UnitTest.py" -v
   ```

## Long-term memory

Trips and preferences can be saved in local Qdrant storage and recalled across
conversations and restarts. Ask to correct or forget a memory; extraction is
model-driven and may miss details. The chat reports memory operation failures.

Configure `MEMORY_USER_ID`, `MEMORY_EMBEDDING_MODEL`,
`MEMORY_EMBEDDING_DIMENSIONS`, `MEMORY_COLLECTION`, and `MEMORY_QDRANT_PATH`
in `.env`. The user ID is shared by the installation, not authentication.
Only one process can use the local database at a time; don't commit or share it.
When changing embedding models, set the correct dimensions and use a new
collection; existing embeddings are not migrated.

Saving or editing sends memory text to Hugging Face; questions and recalled
memories go to the configured model provider. Forgetting removes the Qdrant
record, not copies in the current chat, summaries, telemetry, backups, or
provider records.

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

## Telemetry

Telemetry uses SQLite at `db/telemetry.sqlite3` by default; set
`TELEMETRY_SQLITE_PATH` to change it. For PostgreSQL, set
`TELEMETRY_BACKEND=postgres` and `DB_URL`, then apply `db/postgres_schema.sql`.
Set `USE_DB=False` to write to `db/telemetry.csv` instead.

Use **Telemetry** in the chat header to view the log. It has no authentication;
only expose the app to people who should be able to view it. Summary calls are
model calls labeled `context_summary`, not tool invocations; their outcomes
describe the model call, not subsequent summary validation.
