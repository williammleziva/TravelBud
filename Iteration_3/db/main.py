"""CLI entry point for TravelBud's memory demonstration."""

import sys
import re

from agent.memory import get_trips, get_preferences, qdrant

USER_ID = "user_001"


def run_query(question):
    question_lower = question.lower()

    # 1. Handle unavailable search tools
    if any(word in question_lower for word in ["find", "search", "recommend"]):
        if "hotel" in question_lower or "flight" in question_lower:
            return "Travel search tools are not integrated yet."

    if "attractions" in question_lower or "fun options" in question_lower:
        return "The local attractions tool is not integrated yet."

    # 2. Retrieve all preferences
    if "preferences" in question_lower:
        preferences = get_preferences(USER_ID)

        if not preferences:
            return "No saved preferences found."

        answer = "Your saved travel preferences:\n"

        for preference in preferences:
            answer += f"- {preference['category']}: {preference['value']}\n"

        return answer

    # 3. Retrieve specific preferences
    categories = {
        "hotel budget": ["budget"],
        "food": ["food", "diet", "vegetarian"],
        "activities": ["activities", "interests", "hobbies"],
        "hotel amenities": ["amenities", "wi-fi", "breakfast"]
    }

    for category, keywords in categories.items():
        if any(word in question_lower for word in keywords):
            preferences = get_preferences(USER_ID)

            for preference in preferences:
                if preference["category"] == category:
                    return (
                        f"Your saved {category} preference is "
                        f"{preference['value']}."
                    )

            return f"No saved preference found for {category}."

    # 4. Retrieve travel history
    year_match = re.search(r"\b\d{4}\b", question)
    year = int(year_match.group()) if year_match else None

    months = [
        "January", "February", "March", "April",
        "May", "June", "July", "August",
        "September", "October", "November", "December"
    ]

    month = next(
        (m for m in months
         if re.search(r"\b" + m.lower() + r"\b", question_lower)),
        None
    )

    # Identify destination in a "When did I visit..." question
    destination_match = re.search(
        r"\bwhen did i (?:visit|travel to|go to)\s+(.+?)[?.!]*$",
        question,
        re.IGNORECASE
    )

    destination = (
        destination_match.group(1).strip()
        if destination_match else None
    )

    if year is None and destination is None:
        return "Please specify the year you want to search."

    trips = get_trips(
        USER_ID,
        year=year,
        month=month,
        destination=destination
    )

    if not trips:
        if destination:
            return f"No recorded trips found for {destination}."
        return f"No recorded trips found for {year}."

    answer = "Your recorded trips:\n"

    for trip in trips:
        answer += (
            f"- {trip['destination']} "
            f"in {trip['month']} {trip['year']}\n"
        )

    return answer


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m db.main <travel question>")
        sys.exit(1)

    query = " ".join(sys.argv[1:]).strip()
    answer = run_query(query)

    print("\n--- TravelBud Answer ---")
    print(answer)


if __name__ == "__main__":
    try:
        main()
    finally:
        qdrant.close()
