import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from flask import Flask

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from memory import short_term_memory as stm


class ShortTermMemoryTests(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.app.secret_key = "test"

    def test_context_limit_detection(self):
        self.assertTrue(stm.is_context_limit_error(
            RuntimeError("maximum context length exceeded")
        ))
        self.assertFalse(stm.is_context_limit_error(
            RuntimeError("network timeout")
        ))

    def test_context_window_and_summary_threshold_validation(self):
        with patch.dict(os.environ, {
            "CONTEXT_WINDOW_TOKENS": "16384",
            "CONTEXT_SUMMARY_THRESHOLD_TOKENS": "4096",
        }, clear=False):
            self.assertEqual(stm._context_window(), 16384)
            self.assertEqual(stm._summary_threshold(16384), 4096)

        with patch.dict(os.environ, {"CONTEXT_WINDOW_TOKENS": "not-a-number"}, clear=False):
            with self.assertRaises(ValueError):
                stm._context_window()

    def test_summary_is_injected_before_messages(self):
        messages = [{"role": "user", "content": "Find flights"}]
        with_summary = stm._with_summary("Denver trip in June", messages)

        self.assertEqual(len(with_summary), 3)
        self.assertIn("Prior conversation summary", with_summary[0]["content"])
        self.assertEqual(with_summary[2], messages[0])

    def test_summary_messages_keep_untrusted_data_fields(self):
        turns = [
            {"role": "user", "content": "I prefer vegetarian food"},
            {"role": "assistant", "content": "Saved"},
            {"role": "tool", "content": {"hotel": "data"}},
        ]
        result = stm._summary_messages("old summary", turns)

        payload = result[0]["content"]
        self.assertIn("previous_summary", payload)
        self.assertIn("I prefer vegetarian food", payload)
        self.assertNotIn('"hotel"', payload)

    def test_get_conversation_is_stable_in_a_session(self):
        with self.app.test_request_context("/"):
            first = stm.get_conversation()
            first.messages.append({"role": "user", "content": "Hello"})
            second = stm.get_conversation()

            self.assertIs(first, second)
            self.assertEqual(second.messages[0]["content"], "Hello")

    def test_prepare_context_compacts_completed_turns(self):
        conversation = stm.Conversation()
        messages = [
            {"role": "user", "content": "I want to visit Denver"},
            {"role": "assistant", "content": "What month should we plan?"},
            {"role": "user", "content": "June 2027"},
            {"role": "assistant", "content": "I will plan for June."},
        ]
        response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text="Denver trip in June 2027.")],
            stop_reason="end_turn",
        )

        def mock_request_size(compacted_messages, tools, system_prompt):
            del tools, system_prompt
            if any(
                isinstance(message, dict)
                and isinstance(message.get("content"), str)
                and "Prior conversation summary" in message["content"]
                for message in compacted_messages
            ):
                return 10
            if len(compacted_messages) > 2:
                return 100
            return 10

        with patch.object(stm, "_request_size", side_effect=mock_request_size), \
             patch.object(stm, "_context_window", return_value=100), \
             patch.object(stm, "_summary_threshold", return_value=20), \
             patch.object(stm, "call_with_governance", return_value=response):
            prepared = stm.prepare_context(conversation)(
                messages, "system prompt", [], "run", "q", 1
            )

        self.assertIn("Prior conversation summary", prepared[0]["content"])
        self.assertEqual(conversation.summary, "Denver trip in June 2027.")


if __name__ == "__main__":
    unittest.main()
