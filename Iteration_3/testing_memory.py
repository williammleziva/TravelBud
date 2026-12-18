from db.main import run_query
from agent.memory import qdrant

TEST_CASES = [
    ("M01", "What trips did I take in 2026?",
     ["Denver in June 2026", "Nepal in March 2026"]),

    ("M02", "Where did I travel in March 2026?",
     ["Nepal in March 2026"]),

    ("M03", "When did I visit Denver?",
     ["June 2026"]),

    ("M04", "What trips did I take in 2025?",
     ["New York in September 2025"]),

    ("M05", "What kind of food do I prefer?",
     ["vegetarian"]),

    ("M06", "What is my hotel budget?",
     ["$200 per night"]),

    ("M07", "Where did I travel in 2024?",
     ["No recorded trips found for 2024"]),

    ("M08", "What activities do I enjoy?",
     ["hiking and museums"]),

    ("M09", "What hotel amenities do I prefer?",
     ["free Wi-Fi and breakfast"]),

    ("M10", "What are my travel preferences?",
     ["vegetarian", "$200 per night",
      "hiking and museums", "free Wi-Fi and breakfast"]),

    ("E01", "Where did I travel?",
     ["Please specify the year"]),

    ("E02", "Can you find 5 hotels near me",
     ["Travel search tools are not integrated yet"]),

    ("E03", "What are some fun options in Minneapolis?",
     ["The local attractions tool is not integrated yet"])
]

FORBIDDEN = {
    "M01": ["New York"],
    "M02": ["Denver", "New York"],
    "M04": ["Denver", "Nepal"]
}


def run_tests():
    passed = 0

    print("=" * 50)
    print("TRAVELBUD - GOLDEN SET EVALUATION")
    print("=" * 50)

    for test_id, question, expected in TEST_CASES:
        print(f"\nTest ID: {test_id}")
        print(f"Question: {question}")
        print(f"Expected: {expected}")

        try:
            actual = run_query(question)

            success = all(
                item.lower() in actual.lower()
                for item in expected
            )

            success = success and not any(
                item.lower() in actual.lower()
                for item in FORBIDDEN.get(test_id, [])
            )

        except Exception as error:
            actual = str(error)
            success = False

        print(f"Actual: {actual}")
        print("Result:", "PASS" if success else "FAIL")

        if success:
            passed += 1

    total = len(TEST_CASES)

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)
    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Pass rate: {passed / total * 100:.1f}%")

    return passed == total


if __name__ == "__main__":
    try:
        success = run_tests()
    finally:
        qdrant.close()

    raise SystemExit(0 if success else 1)
