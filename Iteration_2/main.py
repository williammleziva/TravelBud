"""CLI entry point: ask TravelBud a travel question.

Usage:
    python main.py "Find hotels in Minneapolis, Minnesota"
    python main.py "Find flights from MSP to JFK"
"""
import sys

from dotenv import load_dotenv

load_dotenv(override=True)

from agent.loop import run_query


def main():
    if len(sys.argv) < 2:
        print("usage: python main.py <travel question>")
        sys.exit(1)

    query = " ".join(sys.argv[1:]).strip()
    answer = run_query(q_id=None, question=query)
    print("\n--- answer ---")
    print(answer)


if __name__ == "__main__":
    main()
