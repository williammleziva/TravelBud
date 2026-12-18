# Iteration 1: Baseline

This is the first iteration, so there's nothing to diff against. What exists:

- `db/schema.sql`: `licenses`, `billing`, `tickets`, `telemetry`, `golden_qa`, `eval_results`. No `incidents` table, no `actions` table, neither is needed yet.
- `agent/tools.py`: three read-only tools, `get_license`, `get_billing_history`, `get_incident_status` (the last one mocked, since there's no incidents table).
- `agent/governance.py`: the logging wrapper every call goes through. Written and tested before `agent/loop.py` exists.
- `agent/loop.py`: the Reason/Act/Observe loop, hard-capped at `MAX_STEPS = 6`.
- A 5-row `golden_qa` set, seeded by `db/seed.py`.

## What this establishes

Run it, then read your own numbers from `telemetry`. This is the baseline every later iteration gets compared against. See `../README.md` for the exact query.

## Outcome demo

Show the class this, live: insert a ticket asking "How many seats does CUST-001 have, and when does my billing renew?" (it needs both `get_license` and `get_billing_history` in the same turn), run it, then immediately run the `telemetry` query from the README against that `ticket_id`. The visible outcome isn't just a correct answer, it's that every call behind that answer is already sitting in a table you can query, with no extra step. That's the whole pitch of "governance from iteration 1," made concrete in under a minute.

## Closing exercise

Comment out the `call_with_governance` wrapper around one of the three tool calls in `agent/loop.py` (call the tool function directly instead) and re-run a ticket that uses it. The ticket still answers correctly, nothing visibly breaks. Now try to answer "what did that call cost, and how long did it take" from `telemetry` alone. You can't, that row doesn't exist. Put the wrapper back and explain in one sentence why a missing telemetry row is a worse failure mode than a wrong answer: a wrong answer gets noticed, a silent gap in your own cost/latency picture doesn't.
