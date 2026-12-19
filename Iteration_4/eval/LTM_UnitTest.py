import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from memory import qdrant_memory as memory


GOLDEN_CASES = [
    ("M01", "What trips did I take in 2026?", ["Denver in June 2026", "Nepal in March 2026"]),
    ("M02", "Where did I travel in March 2026?", ["Nepal in March 2026"]),
    ("M03", "When did I visit Denver?", ["June 2026"]),
    ("M04", "What trips did I take in 2025?", ["New York in September 2025"]),
    ("M05", "What kind of food do I prefer?", ["vegetarian"]),
    ("M06", "What is my hotel budget?", ["$200 per night"]),
    ("M07", "Where did I travel in 2024?", ["No recorded trips found for 2024"]),
    ("M08", "What activities do I enjoy?", ["hiking and museums"]),
    ("M09", "What hotel amenities do I prefer?", ["free Wi-Fi and breakfast"]),
    ("M10", "What are my travel preferences?", [
        "vegetarian", "$200 per night", "hiking and museums", "free Wi-Fi and breakfast"
    ]),
]


class FakeEmbeddingClient:
    def feature_extraction(self, text, model):
        return SimpleNamespace(tolist=lambda: [0.1, 0.2, 0.3])


class FakeQdrant:
    def __init__(self, records=None):
        self.records = list(records or [])

    def scroll(self, collection_name, scroll_filter, limit, offset, with_payload, with_vectors):
        del collection_name, scroll_filter, limit, offset, with_payload, with_vectors
        return self.records, None

    def upsert(self, collection_name, points):
        del collection_name
        for point in points:
            existing = next((record for record in self.records if record.id == point.id), None)
            if existing is None:
                self.records.append(SimpleNamespace(id=point.id, payload=dict(point.payload)))
            else:
                existing.payload = dict(point.payload)

    def delete(self, collection_name, points_selector):
        del collection_name
        ids = set(points_selector.points)
        self.records = [record for record in self.records if record.id not in ids]


class LongTermMemoryTests(unittest.TestCase):
    def setUp(self):
        self.qdrant = FakeQdrant()
        self._hf_patcher = patch.object(memory, "_hf", FakeEmbeddingClient())
        self._qdrant_patcher = patch.object(memory, "_qdrant", self.qdrant)
        self._hf_patcher.start()
        self._qdrant_patcher.start()

    def tearDown(self):
        self._qdrant_patcher.stop()
        self._hf_patcher.stop()

    def test_remember_and_retrieve_trip(self):
        saved = memory.remember_trip("Denver", "past", "June", 2026)

        self.assertEqual(saved["saved"]["destination"], "Denver")
        retrieved = memory.get_travel_memories()
        self.assertEqual(len(retrieved["memories"]), 1)
        self.assertEqual(retrieved["memories"][0]["text"], "Traveled to Denver in June 2026.")

    def test_remember_preference_and_duplicate_category(self):
        memory.remember_preference("food", "vegetarian")
        replaced = memory.remember_preference("Food", "vegan")

        preferences = memory.get_travel_memories()["memories"]
        self.assertEqual(len(preferences), 1)
        self.assertEqual(replaced["saved"]["value"], "vegan")
        self.assertEqual(preferences[0]["category"], "food")

    def test_edit_and_forget_memory(self):
        saved = memory.remember_trip("Nepal", "past", "March", 2026)
        record_id = None
        record_id = str(self.qdrant.records[0].id)

        edited = memory.edit_memory(record_id, {"status": "planned"})
        self.assertEqual(edited["updated"]["status"], "planned")

        forgotten = memory.forget_memory(record_id)
        self.assertEqual(forgotten["forgotten"]["type"], "trip")
        self.assertEqual(memory.get_travel_memories()["memories"], [])

    def test_invalid_memory_inputs_are_rejected(self):
        with self.assertRaises(memory.MemoryServiceError):
            memory.remember_trip("", "past")
        with self.assertRaises(memory.MemoryServiceError):
            memory.remember_trip("Denver", "maybe")
        with self.assertRaises(memory.MemoryServiceError):
            memory.remember_preference("", "vegetarian")
        with self.assertRaises(memory.MemoryServiceError):
            memory.edit_memory("missing", {"destination": "Denver"})

    def test_client_closed_at_shutdown(self):
        script = """
import sys
from memory import qdrant_memory as memory

memory.token = "local-test"
memory.USER_ID = "test-user"
memory.EMBEDDING_MODEL = "local-test"
memory.EMBEDDING_DIMENSIONS = "3"
memory.COLLECTION = "shutdown-test"
memory.QDRANT_PATH = sys.argv[1]
_, client = memory._get_clients()

class TrackedClient:
    def __init__(self, client):
        self.client = client

    def close(self):
        self.client.close()
        print("Qdrant closed before shutdown", flush=True)

memory._qdrant = TrackedClient(client)
del client
"""
        with tempfile.TemporaryDirectory() as path:
            result = subprocess.run(
                [sys.executable, "-c", script, path],
                cwd=PROJECT_DIR,
                capture_output=True,
                text=True,
                timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Qdrant closed before shutdown", result.stdout)
        self.assertNotIn("Exception ignored", result.stderr)

    def test_memory_schemas_and_golden_cases_are_present(self):
        names = {schema["name"] for schema in memory.MEMORY_SCHEMAS}
        self.assertEqual(names, {
            "get_travel_memories", "remember_trip", "remember_preference",
            "edit_memory", "forget_memory",
        })
        self.assertEqual(len(GOLDEN_CASES), 10)
        self.assertTrue(all(expected for _, _, expected in GOLDEN_CASES))


if __name__ == "__main__":
    unittest.main()
