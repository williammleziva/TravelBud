import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

with patch("dotenv.load_dotenv"):
    import app as chat
from agent import loop


class DevToolEventsTest(unittest.TestCase):
    def setUp(self):
        self.client = chat.app.test_client()
        self.client.get("/")

    def test_tool_arguments_in_progress_and_saved_transcript(self):
        arguments = {
            "city": "Paris <script>alert('x')</script>",
            "options": {"adults": 2, "tags": ["art", "food"]},
        }
        responses = iter([
            SimpleNamespace(content=[
                SimpleNamespace(type="tool_use", id="one", name="test_tool", input=arguments),
                SimpleNamespace(type="tool_use", id="two", name="empty_tool", input={}),
            ]),
            SimpleNamespace(content=[SimpleNamespace(type="text", text="Done")]),
        ])
        progress_during_calls = []

        def capture_progress(**kwargs):
            progress_during_calls.append(self.client.get("/progress").get_json())
            return {"ok": True}

        with (
            patch.object(loop, "call_model", side_effect=lambda *args: next(responses)),
            patch.object(loop, "call_with_governance", side_effect=lambda fn, **kwargs: fn()),
            patch.dict(loop.TOOL_FUNCTIONS, {"test_tool": capture_progress, "empty_tool": capture_progress}),
            patch.object(chat, "_prepare_context", return_value=None),
        ):
            response = self.client.post("/ask", data={"question": "Plan a trip"})

        self.assertEqual(response.status_code, 302)
        first_event = progress_during_calls[0]["events"][0]
        self.assertEqual(first_event["content"], "test_tool")
        self.assertEqual(json.loads(first_event["arguments"]), arguments)
        progress = progress_during_calls[1]
        self.assertEqual(progress["tool_calls"], ["test_tool", "empty_tool"])
        self.assertEqual(json.loads(progress["events"][1]["arguments"]), {})

        page = self.client.get("/").get_data(as_text=True)
        self.assertIn("Tool: test_tool", page)
        self.assertIn("&lt;script&gt;alert", page)
        self.assertNotIn("<script>alert", page)
        self.assertIn("Tool: empty_tool {}", page)


if __name__ == "__main__":
    unittest.main()
