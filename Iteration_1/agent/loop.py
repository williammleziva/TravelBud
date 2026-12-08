"""The Reason/Act/Observe loop for a travel question. Every call, model
or tool, goes through call_with_governance. Stops when the model proposes no
further tool call, or after MAX_STEPS, whichever comes first; which
condition ended the run is always logged to stdout so you can see it.
"""
import json
import urllib.error
import uuid

from agent.governance import call_with_governance
from agent.llm import call_model
from agent.tools import TOOL_SCHEMAS, TOOL_FUNCTIONS, FlightInputError, FlightLookupError, LocationLookupError

MAX_STEPS = 4

SYSTEM_PROMPT = (
    "You are TravelBud, a travel assistant. Use get_hotels(city) to find "
    "hotel listings and get_flights(airport1, airport2, departure_date) for "
    "one-way economy flights for one adult, priced in USD where available. "
    "Ask for the departure date in YYYY-MM-DD format if missing; never guess it. "
    "Flight fares and availability can change. If the user asks "
    "about their current location or nearby places, use get_current_location() "
    "to estimate their city from the machine's IP, then use that city, region, "
    "and country for relevant subsequent searches. Do not call it otherwise. "
    "IP location is approximate and can be wrong, especially with a VPN; "
    "tell the user and let them correct it. An estimated city is not an airport "
    "code: ask for departure and arrival IATA codes rather than guessing. "
    "If location lookup fails, ask the user for their city. Ask for missing "
    "information instead of guessing. Hotel listings do not include prices or "
    "availability. Only state facts returned by the tools, "
    "give the hotel addresses and sources, and explain any limitations "
    "or errors. Credit OpenStreetMap contributors for hotel data."
)

def run_query(q_id, question: str) -> str:
    run_id = str(uuid.uuid4())
    messages = [{"role": "user", "content": question}]
    step = 0

    while step < MAX_STEPS:
        step += 1
        response = call_with_governance(
            lambda: call_model(messages, TOOL_SCHEMAS, SYSTEM_PROMPT),
            call_type="model",
            tool_name=None,
            run_id=run_id,
            q_id=q_id,
            step_number=step,
        )

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        text_blocks = [b.text for b in response.content if b.type == "text"]

        if not tool_uses:
            print(f"[run {run_id}] stopped: no further tool call (step {step})")
            return "\n".join(text_blocks) if text_blocks else "(no answer produced)"

        messages.append({"role": "assistant", "content": response.content})

        tool_results = []
        for tu in tool_uses:
            fn = TOOL_FUNCTIONS.get(tu.name)
            is_error = False
            if fn is None:
                result = {"error": f"unknown tool {tu.name}"}
                is_error = True
            else:
                try:
                    result = call_with_governance(
                        lambda: fn(**tu.input),
                        call_type="tool",
                        tool_name=tu.name,
                        run_id=run_id,
                        q_id=q_id,
                        step_number=step,
                    )
                except (urllib.error.URLError, TimeoutError) as exc:
                    result = {"error": f"{tu.name} could not reach its data service: {exc}"}
                    is_error = True
                except (LocationLookupError, FlightInputError, FlightLookupError) as exc:
                    result = {"error": str(exc)}
                    is_error = True
            tool_result = {"type": "tool_result", "tool_use_id": tu.id, "content": json.dumps(result)}
            if is_error:
                tool_result["is_error"] = True
            tool_results.append(tool_result)
        messages.append({"role": "user", "content": tool_results})

    print(f"[run {run_id}] stopped: hit MAX_STEPS={MAX_STEPS} budget")
    return "(stopped: step budget exhausted before a final answer)"


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Find hotels in Minneapolis, Minnesota."
    print(run_query(None, q))
