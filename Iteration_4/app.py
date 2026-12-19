"""Minimal local web chat for TravelBud.

Run with ``python app.py`` and open http://127.0.0.1:5000.
"""
import json
import os
import sqlite3

import mistune
import psycopg2
from dotenv import load_dotenv
from markupsafe import Markup

load_dotenv(override=True)

from flask import Flask, jsonify, redirect, render_template, request, session, url_for

from agent.governance import read_telemetry
from agent.loop import run_query
from memory.short_term_memory import (
    ContextTooLarge,
    Conversation,
    SummaryError,
    discard_conversation,
    get_conversation,
    is_context_limit_error,
    prepare_context,
)

app = Flask(__name__, template_folder="ui/templates", static_folder="ui/static")
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


class ChatMarkdownRenderer(mistune.HTMLRenderer):
    def image(self, text, url, title=None):
        # Avoid loading model-provided image URLs automatically.
        return self.link(text, url, title)


_chat_markdown = mistune.create_markdown(
    renderer=ChatMarkdownRenderer(escape=True), hard_wrap=True, plugins=["table"]
)


@app.template_filter("chat_markdown")
def chat_markdown(content: str) -> Markup:
    return Markup(_chat_markdown(content))


@app.route("/", methods=["GET"])
def index():
    return render_template("chat.html", messages=get_conversation().transcript, error=None)


@app.route("/telemetry", methods=["GET"])
def telemetry():
    try:
        columns, rows = read_telemetry()
    except (OSError, sqlite3.Error, psycopg2.Error, ValueError):
        app.logger.exception("Could not read telemetry")
        response = app.make_response(
            (render_template("telemetry.html", columns=[], rows=[], error="Could not read the telemetry log."), 500)
        )
    else:
        response = app.make_response(
            render_template("telemetry.html", columns=columns, rows=rows, error=None)
        )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question", "").strip()
    conversation = get_conversation()
    if not question:
        return render_template(
            "chat.html",
            messages=conversation.transcript,
            error="Please enter a message.",
            question="",
        )

    with conversation.lock:
        if conversation.processing:
            return render_template(
                "chat.html",
                messages=conversation.transcript,
                error="A request is already in progress. Please wait.",
                question=question,
            ), 409
        conversation.processing = True
        conversation.events = []
        working = Conversation(messages=list(conversation.messages), summary=conversation.summary)

    def on_tool_call(name, arguments):
        display_name = " ".join(name.split())[:128]
        display_arguments = json.dumps(arguments, ensure_ascii=False)
        with conversation.lock:
            conversation.events.append({
                "role": "tool", "content": display_name, "arguments": display_arguments
            })

    def on_summary(summary):
        with conversation.lock:
            conversation.events.append({"role": "summary", "content": summary})

    try:
        answer = run_query(
            q_id=None,
            question=question,
            messages=working.messages,
            prepare_messages=prepare_context(working, on_summary=on_summary),
            on_tool_call=on_tool_call,
        )
    except Exception as exc:
        if isinstance(exc, SummaryError):
            app.logger.error("Chat request failed: SummaryError: %s", exc)
            error = "TravelBud could not summarize the earlier conversation. Please retry or start a new conversation."
            status = 500
        elif isinstance(exc, ContextTooLarge) or is_context_limit_error(exc):
            app.logger.error("Chat request failed: %s", type(exc).__name__)
            error = "This request or its results are too large for the context window. Shorten it or start a new conversation."
            status = 413
        else:
            app.logger.error("Chat request failed: %s", type(exc).__name__)
            error = "TravelBud could not complete your request. Please try again or start a new conversation."
            status = 500
        return render_template(
            "chat.html", messages=conversation.transcript, error=error, question=question
        ), status
    else:
        with conversation.lock:
            conversation.messages = working.messages
            conversation.summary = working.summary
            conversation.transcript.append({"role": "user", "content": question})
            conversation.transcript.extend(conversation.events)
            conversation.transcript.append({"role": "assistant", "content": answer})
    finally:
        with conversation.lock:
            conversation.processing = False
    return redirect(url_for("index"))


@app.route("/progress", methods=["GET"])
def progress():
    conversation = get_conversation()
    with conversation.lock:
        events = list(conversation.events)
        response = jsonify(
            processing=conversation.processing,
            tool_calls=[event["content"] for event in events if event["role"] == "tool"],
            events=events,
        )
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/new", methods=["POST"])
def new_conversation():
    old_id = session.pop("conversation_id", None)
    if old_id is not None:
        discard_conversation(old_id)
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=False)
