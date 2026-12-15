import csv
import json
import os
import tempfile
import threading
import unittest
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app as web
from agent import llm


def text_response(text, stop_reason=None):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
    )


def governance(fn, **_kwargs):
    return fn()


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(
            os.environ, {"MODEL_MODE": "quality", "MAX_OUTPUT_TOKENS": "4096"}, clear=False
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def prepare(self, conversation, window, tools=None, on_summary=None):
        with patch.dict(os.environ, {"CONTEXT_WINDOW_TOKENS": str(window)}):
            return web._prepare_context(conversation, on_summary=on_summary)(
                conversation.messages, "system", tools or [], "run", None, 1
            )

    def test_budget_boundary_and_request_components_for_both_providers(self):
        messages = [{"role": "user", "content": "hello"}]
        tools = [{"name": "lookup", "description": "d", "input_schema": {"type": "object"}}]
        for mode in ("quality", "cheap"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"MODEL_MODE": mode}):
                size = web._request_size(messages, tools, "system")
                self.assertGreater(size, web._request_size(messages, [], "system"))
                self.assertGreater(size, web._request_size(messages, tools, ""))
                self.assertGreaterEqual(size, llm.max_output_tokens() + web.CONTEXT_SAFETY_TOKENS)
                self.assertEqual(self.prepare(web.Conversation(messages=list(messages)), size, tools), messages)
                with self.assertRaises(web.ContextTooLarge):
                    self.prepare(web.Conversation(messages=list(messages)), size - 1, tools)

    def test_budget_reserves_configured_output_limit(self):
        messages = [{"role": "user", "content": "hello"}]
        with patch.dict(os.environ, {"MAX_OUTPUT_TOKENS": "1024"}):
            small = web._request_size(messages, [], "system")
        with patch.dict(os.environ, {"MAX_OUTPUT_TOKENS": "4096"}):
            large = web._request_size(messages, [], "system")
        self.assertEqual(large - small, 3072)

    def test_context_window_must_leave_room_for_output(self):
        with patch.dict(os.environ, {"MAX_OUTPUT_TOKENS": "4096", "CONTEXT_WINDOW_TOKENS": "4608"}):
            with self.assertRaisesRegex(ValueError, "CONTEXT_WINDOW_TOKENS"):
                web._context_window()

    def test_summary_threshold_defaults_to_window_and_rejects_invalid_values(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(web._summary_threshold(16384), 16384)
        with patch.dict(os.environ, {"CONTEXT_SUMMARY_THRESHOLD_TOKENS": "20000"}):
            self.assertEqual(web._summary_threshold(16384), 16384)
            self.assertEqual(web._summary_threshold(131072), 20000)
        for value in ("0", "-1", "invalid"):
            with self.subTest(value=value), patch.dict(
                os.environ, {"CONTEXT_SUMMARY_THRESHOLD_TOKENS": value}
            ), self.assertRaisesRegex(ValueError, "CONTEXT_SUMMARY_THRESHOLD_TOKENS"):
                web._summary_threshold(131072)

    def test_summarizes_at_configured_threshold_before_hard_limit(self):
        history = [
            {"role": "user", "content": "x" * 35000},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "next"},
        ]
        size = web._request_size(history, [], "system")
        self.assertGreater(size, 20000)
        self.assertLess(size, 131072)
        with patch.dict(os.environ, {"CONTEXT_SUMMARY_THRESHOLD_TOKENS": str(size)}), patch(
            "app.call_model", return_value=text_response("summary")
        ) as model, patch("app.call_with_governance", side_effect=governance):
            self.prepare(web.Conversation(messages=list(history)), 131072)
            model.assert_not_called()
        conversation = web.Conversation(messages=list(history))
        with patch.dict(os.environ, {"CONTEXT_SUMMARY_THRESHOLD_TOKENS": "20000"}), patch(
            "app.call_model", return_value=text_response("summary")
        ) as model, patch("app.call_with_governance", side_effect=governance):
            self.prepare(conversation, 131072)
        model.assert_called_once()
        self.assertEqual(conversation.summary, "summary")
        self.assertEqual(conversation.messages, history[2:])

    def test_active_turn_can_exceed_summary_threshold_but_not_hard_limit(self):
        messages = [{"role": "user", "content": "x" * 35000}]
        with patch.dict(os.environ, {"CONTEXT_SUMMARY_THRESHOLD_TOKENS": "20000"}), patch(
            "app.call_model"
        ) as model:
            self.assertEqual(self.prepare(web.Conversation(messages=list(messages)), 131072), messages)
            with self.assertRaises(web.ContextTooLarge):
                self.prepare(web.Conversation(messages=list(messages)), 16384)
        model.assert_not_called()

    def test_failed_early_summary_validation_keeps_usable_context(self):
        history = [
            {"role": "user", "content": "x" * 35000},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "next"},
        ]
        for response in (text_response(""), text_response("partial", "max_tokens"), text_response("s" * 80000)):
            conversation = web.Conversation(messages=list(history))
            callback = Mock()
            with self.subTest(response=response.stop_reason), patch.dict(
                os.environ, {"CONTEXT_SUMMARY_THRESHOLD_TOKENS": "20000"}
            ), patch("app.call_model", return_value=response), patch(
                "app.call_with_governance", side_effect=governance
            ), self.assertLogs(web.app.logger, level="WARNING") as logs:
                prepared = self.prepare(conversation, 131072, on_summary=callback)
            self.assertEqual(prepared, history)
            self.assertEqual(conversation.messages, history)
            self.assertEqual(conversation.summary, "")
            self.assertIn("continuing without compaction", logs.output[0])
            callback.assert_not_called()

    def test_summarizes_old_complete_turn_and_preserves_recent_tool_pair(self):
        tool_call = SimpleNamespace(type="tool_use", id="t1", name="lookup", input={"city": "Paris"})
        history = [
            {"role": "user", "content": "Old trip " + "x" * 10000},
            {"role": "assistant", "content": "Old answer"},
            {"role": "user", "content": "Recent trip"},
            {"role": "assistant", "content": [tool_call]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "source"}]},
            {"role": "assistant", "content": "Recent answer"},
            {"role": "user", "content": "Follow up"},
        ]
        conversation = web.Conversation(messages=list(history))
        window = web._request_size(history, [], "system") - 100
        with patch("app.call_model", return_value=text_response("Old trip summary")) as model, patch(
            "app.call_with_governance", side_effect=governance
        ) as governed:
            prepared = self.prepare(conversation, window)
        self.assertEqual(conversation.summary, "Old trip summary")
        self.assertEqual(conversation.messages, history[2:])
        self.assertEqual(prepared[2:], history[2:])
        self.assertEqual(model.call_args.args[1], [])
        self.assertEqual(governed.call_args.kwargs["call_type"], "model")
        self.assertEqual(governed.call_args.kwargs["tool_name"], "context_summary")
        summarized = json.loads(model.call_args.args[0][0]["content"])
        self.assertEqual(summarized["completed_turns"][0]["content"], history[0]["content"])

    def test_summary_calls_are_labeled_in_telemetry_for_success_and_error(self):
        history = [
            {"role": "user", "content": "x" * 8000},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "next " + "y" * 1200},
        ]
        window = web._request_size(history, [], "system") - 100
        response = text_response("summary")
        response.usage = SimpleNamespace(input_tokens=123, output_tokens=45)
        with tempfile.TemporaryDirectory() as directory, patch(
            "agent.governance.DB_LOG_DIR", Path(directory)
        ), patch("agent.governance.USE_DB", False), patch(
            "app.call_model", side_effect=[response, RuntimeError("model failed")]
        ):
            self.prepare(web.Conversation(messages=list(history)), window)
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                self.prepare(web.Conversation(messages=list(history)), window)
            with (Path(directory) / "telemetry.csv").open(newline="") as telemetry:
                rows = list(csv.DictReader(telemetry))
        self.assertEqual([row["call_type"] for row in rows], ["model", "model"])
        self.assertEqual([row["tool_name"] for row in rows], ["context_summary", "context_summary"])
        self.assertEqual([row["outcome"] for row in rows], ["success", "error"])
        self.assertEqual((rows[0]["tokens_in"], rows[0]["tokens_out"]), ("123", "45"))
        self.assertEqual(rows[1]["error_type"], "RuntimeError")

    def test_large_completed_flight_results_are_not_sent_to_summarizer(self):
        tool_call = SimpleNamespace(type="tool_use", id="flight1", name="get_flights", input={})
        history = [
            {"role": "user", "content": "Help plan a trip"},
            {"role": "assistant", "content": "Where would you like to go?"},
            {"role": "user", "content": "Find Seattle flights"},
            {"role": "assistant", "content": [tool_call]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "flight1", "content": "raw-flight-" * 3000}
            ]},
            {"role": "assistant", "content": "United has a Seattle option."},
            {"role": "user", "content": "I'll do the united seattle option, I'd like to get back home April 11th"},
        ]
        for mode in ("quality", "cheap"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"MODEL_MODE": mode}):
                conversation = web.Conversation(messages=list(history))
                with patch("app.call_model", return_value=text_response("United Seattle option")) as model, patch(
                    "app.call_with_governance", side_effect=governance
                ):
                    prepared = self.prepare(conversation, 16384)
                summarized = json.loads(model.call_args.args[0][0]["content"])["completed_turns"]
                self.assertEqual(summarized, [history[0], history[1], history[2], history[5]])
                self.assertEqual(conversation.messages, history[6:])
                self.assertEqual(prepared[-1], history[-1])

    def test_rolling_summary_and_complete_tool_turn_are_summarized_together(self):
        tool_call = SimpleNamespace(type="tool_use", id="t1", name="lookup", input={})
        history = [
            {"role": "user", "content": "x" * 8000},
            {"role": "assistant", "content": [tool_call]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "found"}]},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "next"},
        ]
        conversation = web.Conversation(messages=list(history), summary="earlier")
        window = web._request_size(web._with_summary("earlier", history), [], "system") - 100
        with patch("app.call_model", return_value=text_response("updated summary")) as model, patch(
            "app.call_with_governance", side_effect=governance
        ):
            self.prepare(conversation, window)
        summarized = json.loads(model.call_args.args[0][0]["content"])
        self.assertEqual(summarized["previous_summary"], "earlier")
        self.assertEqual(summarized["completed_turns"], [history[0], history[3]])
        self.assertEqual(conversation.summary, "updated summary")

    def test_nonshrinking_summary_is_retried_once(self):
        history = [
            {"role": "user", "content": "x" * 1000},
            {"role": "assistant", "content": "y" * 1000},
            {"role": "user", "content": "z" * 4000},
        ]
        window = web._request_size(history, [], "system") - 100
        conversation = web.Conversation(messages=list(history))
        on_summary = Mock()
        with patch("app.call_model", side_effect=[text_response("s" * 4000), text_response("short")]) as model, patch(
            "app.call_with_governance", side_effect=governance
        ):
            self.prepare(conversation, window, on_summary=on_summary)
        self.assertEqual(model.call_count, 2)
        self.assertIn("much shorter", model.call_args.args[2])
        on_summary.assert_called_once_with("short")
        self.assertEqual(conversation.summary, "short")
        self.assertEqual(conversation.messages, history[2:])

    def test_nonshrinking_retry_preserves_original_history(self):
        history = [
            {"role": "user", "content": "x" * 1000},
            {"role": "assistant", "content": "y" * 1000},
            {"role": "user", "content": "z" * 4000},
        ]
        window = web._request_size(history, [], "system") - 100
        conversation = web.Conversation(messages=list(history))
        with patch("app.call_model", return_value=text_response("s" * 4000)) as model, patch(
            "app.call_with_governance", side_effect=governance
        ), self.assertRaisesRegex(web.SummaryError, "did not reduce"):
            self.prepare(conversation, window)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(conversation.messages, history)
        self.assertEqual(conversation.summary, "")

    def test_nonshrinking_summary_retries_with_more_completed_turns(self):
        history = [
            {"role": "user", "content": "x" * 9000},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second trip " + "y" * 2000},
            {"role": "assistant", "content": "second answer"},
            {"role": "user", "content": "z" * 1000},
        ]
        window = web._request_size(history, [], "system") - 100
        conversation = web.Conversation(messages=list(history))
        with patch("app.call_model", side_effect=[text_response("s" * 12000), text_response("short")]) as model, patch(
            "app.call_with_governance", side_effect=governance
        ):
            self.prepare(conversation, window)
        first = json.loads(model.call_args_list[0].args[0][0]["content"])
        second = json.loads(model.call_args_list[1].args[0][0]["content"])
        self.assertEqual(first["completed_turns"], history[:2])
        self.assertEqual(second["completed_turns"], history[:4])
        self.assertEqual(conversation.messages, history[4:])

    def test_completed_visible_turn_too_large_for_summary_is_not_discarded(self):
        history = [
            {"role": "user", "content": "x" * 30000},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "follow up"},
        ]
        conversation = web.Conversation(messages=list(history))
        with patch("app.call_model") as model, self.assertRaisesRegex(web.SummaryError, "too large to summarize"):
            self.prepare(conversation, 16384)
        model.assert_not_called()
        self.assertEqual(conversation.messages, history)
        self.assertEqual(conversation.summary, "")

    def test_failed_or_truncated_summary_does_not_remove_turn(self):
        history = [
            {"role": "user", "content": "x" * 8000},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "next"},
        ]
        for response in (text_response("", None), text_response("partial", "max_tokens")):
            conversation = web.Conversation(messages=list(history), summary="earlier")
            window = web._request_size(web._with_summary("earlier", history), [], "system") - 100
            with self.subTest(response=response), patch("app.call_model", return_value=response), patch(
                "app.call_with_governance", side_effect=governance
            ), self.assertRaises(web.SummaryError):
                self.prepare(conversation, window)
            self.assertEqual(conversation.messages, history)
            self.assertEqual(conversation.summary, "earlier")

    def test_summary_is_updated_on_later_compaction(self):
        conversation = web.Conversation(messages=[
            {"role": "user", "content": "first " + "x" * 8000},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "second " + "z" * 1200},
        ])
        with patch("app.call_model", side_effect=[text_response("first summary"), text_response("updated")]) as model, patch(
            "app.call_with_governance", side_effect=governance
        ):
            window = web._request_size(conversation.messages, [], "system") - 100
            self.prepare(conversation, window)
            conversation.messages.extend([
                {"role": "assistant", "content": "y" * 8000},
                {"role": "user", "content": "third " + "z" * 1200},
            ])
            window = web._request_size(
                web._with_summary(conversation.summary, conversation.messages), [], "system"
            ) - 100
            self.prepare(conversation, window)
        second_input = json.loads(model.call_args.args[0][0]["content"])
        self.assertEqual(second_input["previous_summary"], "first summary")
        self.assertEqual(conversation.summary, "updated")
        self.assertEqual(conversation.messages, [{"role": "user", "content": "third " + "z" * 1200}])


class ProviderTests(unittest.TestCase):
    def test_output_limit_defaults_and_validation(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(llm.max_output_tokens(), 4096)
        for value in ("0", "-1", "invalid"):
            with self.subTest(value=value), patch.dict(os.environ, {"MAX_OUTPUT_TOKENS": value}):
                with self.assertRaisesRegex(ValueError, "MAX_OUTPUT_TOKENS"):
                    llm.max_output_tokens()

    def test_provider_requests_use_configured_limit_and_optional_tools(self):
        hf_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="summary", tool_calls=[]), finish_reason="stop")],
            usage=None,
        )
        hf_create = Mock(return_value=hf_response)
        hf_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=hf_create)))
        anthropic_create = Mock(return_value=text_response("summary"))
        anthropic_client = SimpleNamespace(messages=SimpleNamespace(create=anthropic_create))
        with patch.dict(os.environ, {
            "HUGGINGFACEHUB_API_TOKEN": "test", "ANTHROPIC_API_KEY": "test", "MAX_OUTPUT_TOKENS": "3072"
        }), patch(
            "agent.llm.InferenceClient", return_value=hf_client
        ), patch("agent.llm.anthropic.Anthropic", return_value=anthropic_client):
            llm.call_model_hf([{"role": "user", "content": "data"}], [], "system")
            llm.call_model_anthropic([{"role": "user", "content": "data"}], [], "system")
            tools = [{"name": "lookup", "description": "d", "input_schema": {"type": "object"}}]
            llm.call_model_hf([{"role": "user", "content": "data"}], tools, "system")
            llm.call_model_anthropic([{"role": "user", "content": "data"}], tools, "system")
        for create in (hf_create, anthropic_create):
            self.assertNotIn("tools", create.call_args_list[0].kwargs)
            self.assertEqual(create.call_args_list[0].kwargs["max_tokens"], 3072)
            self.assertEqual(create.call_args_list[1].kwargs["max_tokens"], 3072)
        self.assertEqual(hf_create.call_args.kwargs["messages"][0]["role"], "system")
        self.assertEqual(hf_create.call_args.kwargs["tools"][0]["function"]["name"], "lookup")
        self.assertEqual(anthropic_create.call_args.kwargs["system"], "system")
        self.assertEqual(anthropic_create.call_args.kwargs["tools"], tools)


class ChatRouteTests(unittest.TestCase):
    def setUp(self):
        web.app.config.update(TESTING=True)
        web.CONVERSATIONS.clear()
        self.client = web.app.test_client()
        self.environment = patch.dict(
            os.environ, {
                "MODEL_MODE": "quality", "CONTEXT_WINDOW_TOKENS": "16384", "MAX_OUTPUT_TOKENS": "4096"
            }, clear=False
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.addCleanup(web.CONVERSATIONS.clear)
        summary_model = patch("app.call_model", side_effect=AssertionError("unexpected summary call"))
        summary_model.start()
        self.addCleanup(summary_model.stop)

    def conversation(self):
        with self.client.session_transaction() as session:
            return web.CONVERSATIONS[session["conversation_id"]]

    def test_assistant_markdown_renders_and_user_text_stays_literal(self):
        question = "**My request** <b>text</b>"
        answer = (
            "**Flight options**\n"
            "- **United**: morning\n"
            "- Delta: evening\n\n"
            "1. Choose a flight\n"
            "2. Check the fare\n\n"
            "First line\nSecond line\n\n"
            "`**not bold**`"
        )
        with patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", return_value=text_response(answer)
        ):
            response = self.client.post("/ask", data={"question": question}, follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"<strong>Flight options</strong>", response.data)
        self.assertIn(b"<ul>", response.data)
        self.assertIn(b"<li><strong>United</strong>: morning</li>", response.data)
        self.assertIn(b"<ol>", response.data)
        self.assertIn(b"First line<br />\nSecond line", response.data)
        self.assertIn(b"<code>**not bold**</code>", response.data)
        self.assertIn(b"**My request** &lt;b&gt;text&lt;/b&gt;", response.data)
        self.assertEqual(self.conversation().transcript[-1]["content"], answer)

    def test_assistant_markdown_escapes_html_and_does_not_load_images(self):
        answer = (
            '<script>alert("unsafe")</script>\n\n'
            "[safe](https://example.com)\n\n"
            "[unsafe](javascript:alert%281%29)\n\n"
            "![image](https://example.com/image.png)"
        )
        with patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", return_value=text_response(answer)
        ):
            response = self.client.post("/ask", data={"question": "hello"}, follow_redirects=True)
        self.assertIn(b"&lt;script&gt;alert", response.data)
        self.assertNotIn(b'<script>alert("unsafe")</script>', response.data)
        self.assertIn(b'href="https://example.com"', response.data)
        self.assertNotIn(b'href="javascript:', response.data)
        self.assertIn(b'href="https://example.com/image.png"', response.data)
        self.assertNotIn(b'src="https://example.com/image.png"', response.data)

    def test_failure_after_tool_call_rolls_back_and_allows_retry(self):
        tool_call = SimpleNamespace(type="tool_use", id="t1", name="lookup", input={})
        with patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", side_effect=[text_response("first answer"), text_response("retry answer")]
        ):
            self.client.post("/ask", data={"question": "first"})
            before = self.conversation()
            old_messages = list(before.messages)
            old_transcript = list(before.transcript)
            with patch("agent.loop.call_model", return_value=SimpleNamespace(content=[tool_call])), patch.dict(
                "agent.loop.TOOL_FUNCTIONS", {"lookup": lambda: "x" * 30000}
            ):
                failed = self.client.post("/ask", data={"question": "find things"})
            self.assertIn(b"too large", failed.data)
            self.assertIn(b"find things", failed.data)
            self.assertEqual(before.messages, old_messages)
            self.assertEqual(before.transcript, old_transcript)
            retry = self.client.post("/ask", data={"question": "retry"})
        self.assertEqual(retry.status_code, 302)
        self.assertEqual(before.transcript[-1]["content"], "retry answer")

    def test_provider_error_preserves_input_and_reports_context_overflow(self):
        with patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", side_effect=RuntimeError("maximum context length exceeded")
        ):
            response = self.client.post("/ask", data={"question": "my request"})
        self.assertIn(b"too large", response.data)
        self.assertEqual(response.status_code, 413)
        self.assertIn(b"my request", response.data)
        self.assertEqual(self.conversation().messages, [])
        self.assertEqual(self.conversation().transcript, [])

    def test_summary_error_is_distinct_and_logged_without_conversation(self):
        self.client.get("/")
        conversation = self.conversation()
        conversation.messages = [{"role": "user", "content": "private earlier message"}]
        conversation.transcript = list(conversation.messages)
        with patch("app.run_query", side_effect=web.SummaryError("Summary was truncated")), self.assertLogs(
            web.app.logger, level="ERROR"
        ) as logs:
            response = self.client.post("/ask", data={"question": "private follow up"})
        self.assertEqual(response.status_code, 500)
        self.assertIn(b"could not summarize", response.data)
        self.assertIn(b"private follow up", response.data)
        self.assertEqual(conversation.messages, [{"role": "user", "content": "private earlier message"}])
        self.assertIn("Summary was truncated", logs.output[0])
        self.assertNotIn("private", logs.output[0])

    @patch.dict(os.environ, {"MODEL_MODE": "cheap", "CONTEXT_WINDOW_TOKENS": "131072",
                            "CONTEXT_SUMMARY_THRESHOLD_TOKENS": "20000"})
    def test_chat_summarizes_at_early_threshold_and_shows_dev_event(self):
        self.client.get("/")
        conversation = self.conversation()
        conversation.messages = [
            {"role": "user", "content": "x" * 35000},
            {"role": "assistant", "content": "old answer"},
        ]
        conversation.transcript = list(conversation.messages)
        with patch("app.call_model", return_value=text_response("trip summary")) as summary_model, patch(
            "app.call_with_governance", side_effect=governance
        ), patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", return_value=text_response("new answer")
        ) as model:
            response = self.client.post("/ask", data={"question": "next"})
        self.assertEqual(response.status_code, 302)
        summary_model.assert_called_once()
        self.assertEqual(conversation.summary, "trip summary")
        self.assertEqual(conversation.transcript[-2], {"role": "summary", "content": "trip summary"})
        self.assertIn("trip summary", model.call_args.args[0][0]["content"])

    def test_follow_up_after_large_flight_result_succeeds(self):
        self.client.get("/")
        conversation = self.conversation()
        tool_call = SimpleNamespace(type="tool_use", id="flight1", name="get_flights", input={})
        conversation.messages = [
            {"role": "user", "content": "Help plan a trip"},
            {"role": "assistant", "content": "Where?"},
            {"role": "user", "content": "Find Seattle flights"},
            {"role": "assistant", "content": [tool_call]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "flight1", "content": "raw-flight-" * 3000}
            ]},
            {"role": "assistant", "content": "United has a Seattle option."},
        ]
        conversation.transcript = [message for message in conversation.messages if isinstance(message["content"], str)]
        follow_up = "I'll do the united seattle option, I'd like to get back home April 11th"
        with patch("app.call_model", return_value=text_response("United Seattle option")), patch(
            "app.call_with_governance", side_effect=governance
        ), patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", return_value=text_response("Let's look for a return flight.")
        ) as model:
            response = self.client.post("/ask", data={"question": follow_up})
        self.assertEqual(response.status_code, 302)
        self.assertIn("United Seattle option", model.call_args.args[0][0]["content"])
        self.assertEqual(model.call_args.args[0][-1]["content"], follow_up)
        self.assertEqual(conversation.transcript[-1]["content"], "Let's look for a return flight.")

    def test_two_large_flight_results_fit_in_expanded_context(self):
        @dataclass
        class Flight:
            number: int
            details: str

        departure_date = (date.today() + timedelta(days=30)).isoformat()
        flights = [Flight(number=index, details="x" * 1800) for index in range(60)]
        calls = [
            SimpleNamespace(
                type="tool_use", id="out", name="get_flights",
                input={"airport1": "MSP", "airport2": "SEA", "departure_date": departure_date},
            ),
            SimpleNamespace(
                type="tool_use", id="back", name="get_flights",
                input={"airport1": "SEA", "airport2": "MSP", "departure_date": departure_date},
            ),
        ]
        with patch.dict(os.environ, {"MODEL_MODE": "cheap", "CONTEXT_WINDOW_TOKENS": "131072"}), patch(
            "agent.tools.search_flights", return_value=flights
        ), patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", side_effect=[
                SimpleNamespace(content=[calls[0]]),
                SimpleNamespace(content=[calls[1]]),
                text_response("Here are flight options."),
            ]
        ) as model:
            response = self.client.post("/ask", data={"question": "Find a round trip"})
            messages, tools, system_prompt = model.call_args.args
            size = web._request_size(messages, tools, system_prompt)
        self.assertEqual(response.status_code, 302)
        self.assertGreater(size, 16384)
        self.assertLessEqual(size, 131072)
        for index in (2, 4):
            result = json.loads(messages[index]["content"][0]["content"])
            self.assertEqual(len(result["flights"]), 10)
            self.assertEqual(result["total_results"], 60)

    def test_tool_progress_is_live_private_and_preserved_in_transcript(self):
        self.client.get("/")
        with self.client.session_transaction() as session:
            conversation_id = session["conversation_id"]
        poller = web.app.test_client()
        with poller.session_transaction() as session:
            session["conversation_id"] = conversation_id
        started = threading.Event()
        release = threading.Event()
        responses = []
        tool_call = SimpleNamespace(type="tool_use", id="t1", name="lookup", input={"detail": "private"})

        def lookup(**_kwargs):
            started.set()
            if not release.wait(5):
                raise TimeoutError("test timed out")
            return {"result": "private result"}

        with patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", side_effect=[SimpleNamespace(content=[tool_call]), text_response("answer")]
        ), patch.dict("agent.loop.TOOL_FUNCTIONS", {"lookup": lookup}):
            worker = threading.Thread(
                target=lambda: responses.append(self.client.post("/ask", data={"question": "hello"}))
            )
            worker.start()
            try:
                self.assertTrue(started.wait(5))
                progress = poller.get("/progress")
                self.assertEqual(progress.json, {
                    "processing": True,
                    "tool_calls": ["lookup"],
                    "events": [{"role": "tool", "content": "lookup"}],
                })
                self.assertEqual(progress.headers["Cache-Control"], "no-store")
                self.assertEqual(poller.post("/ask", data={"question": "another"}).status_code, 409)
                other = web.app.test_client().get("/progress")
                self.assertEqual(other.json["tool_calls"], [])
            finally:
                release.set()
                worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(responses[0].status_code, 302)
        self.assertEqual(poller.get("/progress").json["processing"], False)
        self.assertEqual(self.conversation().transcript, [
            {"role": "user", "content": "hello"},
            {"role": "tool", "content": "lookup"},
            {"role": "assistant", "content": "answer"},
        ])
        page = poller.get("/")
        self.assertIn(b"Tool: lookup", page.data)
        self.assertNotIn(b"private", page.data)

    def test_summary_is_live_ordered_and_escaped_in_dev_transcript(self):
        self.client.get("/")
        conversation = self.conversation()
        conversation.messages = [
            {"role": "user", "content": "x" * 22000},
            {"role": "assistant", "content": "old answer"},
        ]
        conversation.transcript = list(conversation.messages)
        with self.client.session_transaction() as session:
            conversation_id = session["conversation_id"]
        poller = web.app.test_client()
        with poller.session_transaction() as session:
            session["conversation_id"] = conversation_id
        started = threading.Event()
        release = threading.Event()
        responses = []
        summary = "Trip to Seattle\n<script>alert('test')</script>"
        tool_call = SimpleNamespace(type="tool_use", id="t1", name="lookup", input={})

        def lookup():
            started.set()
            if not release.wait(5):
                raise TimeoutError("test timed out")
            return {"result": "raw result"}

        with patch("app.call_model", return_value=text_response(summary)), patch(
            "app.call_with_governance", side_effect=governance
        ), patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", side_effect=[SimpleNamespace(content=[tool_call]), text_response("answer")]
        ), patch.dict("agent.loop.TOOL_FUNCTIONS", {"lookup": lookup}):
            worker = threading.Thread(
                target=lambda: responses.append(self.client.post("/ask", data={"question": "follow up"}))
            )
            worker.start()
            try:
                self.assertTrue(started.wait(5))
                progress = poller.get("/progress")
                self.assertEqual(progress.json["events"], [
                    {"role": "summary", "content": summary},
                    {"role": "tool", "content": "lookup"},
                ])
                self.assertEqual(web.app.test_client().get("/progress").json["events"], [])
            finally:
                release.set()
                worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(responses[0].status_code, 302)
        self.assertEqual(conversation.transcript[-4:], [
            {"role": "user", "content": "follow up"},
            {"role": "summary", "content": summary},
            {"role": "tool", "content": "lookup"},
            {"role": "assistant", "content": "answer"},
        ])
        page = poller.get("/")
        self.assertIn(b'class="tool-event summary-event"', page.data)
        self.assertIn(b"Summary: Trip to Seattle\n&lt;script&gt;", page.data)
        self.assertNotIn(b"<script>alert('test')</script>", page.data)
        self.assertNotIn(b"raw result", page.data)

    def test_successful_compaction_is_rolled_back_if_model_fails(self):
        self.client.get("/")
        conversation = self.conversation()
        conversation.messages = [
            {"role": "user", "content": "x" * 22000},
            {"role": "assistant", "content": "old answer"},
        ]
        conversation.transcript = list(conversation.messages)
        old_messages = list(conversation.messages)
        old_transcript = list(conversation.transcript)
        with patch("app.call_model", return_value=text_response("old summary")) as summary_model, patch(
            "app.call_with_governance", side_effect=governance
        ), patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model", side_effect=RuntimeError("provider unavailable")
        ):
            response = self.client.post("/ask", data={"question": "next"})
        summary_model.assert_called_once()
        self.assertIn(b"could not complete", response.data)
        self.assertEqual(conversation.messages, old_messages)
        self.assertEqual(conversation.transcript, old_transcript)
        self.assertEqual(conversation.summary, "")

    def test_compaction_preserves_transcript_for_both_providers(self):
        for mode in ("quality", "cheap"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"MODEL_MODE": mode}):
                client = web.app.test_client()
                client.get("/")
                with client.session_transaction() as session:
                    conversation = web.CONVERSATIONS[session["conversation_id"]]
                conversation.messages = [
                    {"role": "user", "content": "x" * 22000},
                    {"role": "assistant", "content": "old answer"},
                ]
                conversation.transcript = list(conversation.messages)
                old_transcript = list(conversation.transcript)
                with patch("app.call_model", return_value=text_response("old summary")), patch(
                    "app.call_with_governance", side_effect=governance
                ), patch("agent.loop.call_with_governance", side_effect=governance), patch(
                    "agent.loop.call_model", return_value=text_response("new answer")
                ) as model:
                    response = client.post("/ask", data={"question": "next"})
                self.assertEqual(response.status_code, 302)
                self.assertEqual(conversation.summary, "old summary")
                self.assertEqual(conversation.transcript[:2], old_transcript)
                self.assertEqual(conversation.transcript[-1]["content"], "new answer")
                sent = model.call_args.args[0]
                self.assertIn("old summary", sent[0]["content"])
                self.assertEqual(sent[-1]["content"], "next")

    def test_hotel_result_can_be_retried_with_a_larger_context_budget(self):
        tool_call = SimpleNamespace(type="tool_use", id="t1", name="lookup", input={})
        hotels = {
            "hotels": [
                {"name": f"Hotel {i}", "address": "123 Main Street, Minneapolis, Minnesota",
                 "latitude": "44.9778", "longitude": "-93.2650"}
                for i in range(30)
            ],
            "source": "OpenStreetMap contributors",
        }
        with patch("agent.loop.call_with_governance", side_effect=governance), patch(
            "agent.loop.call_model",
            side_effect=[
                SimpleNamespace(content=[tool_call]),
                SimpleNamespace(content=[tool_call]),
                text_response("Found hotels"),
            ],
        ), patch.dict("agent.loop.TOOL_FUNCTIONS", {"lookup": lambda: hotels}):
            with patch.dict(os.environ, {"CONTEXT_WINDOW_TOKENS": "8192"}):
                response = self.client.post("/ask", data={"question": "Find hotels"})
            self.assertIn(b"too large", response.data)
            self.assertEqual(self.conversation().messages, [])
            response = self.client.post("/ask", data={"question": "Find hotels"})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.conversation().transcript[-1]["content"], "Found hotels")


if __name__ == "__main__":
    unittest.main()
