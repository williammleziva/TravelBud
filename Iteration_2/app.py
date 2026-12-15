"""Minimal local web chat for TravelBud.

Run with ``python app.py`` and open http://127.0.0.1:5000.
"""
import os
import uuid

from dotenv import load_dotenv

load_dotenv(override=True)

from flask import Flask, redirect, render_template, request, session, url_for

from agent.loop import run_query

app = Flask(__name__, template_folder="ui/templates", static_folder="ui/static")
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

# Keep tool protocol messages on the server rather than in the signed cookie.
CONVERSATIONS: dict[str, list] = {}


def _conversation() -> list:
    conversation_id = session.get("conversation_id")
    if conversation_id is None:
        conversation_id = str(uuid.uuid4())
        session["conversation_id"] = conversation_id
    return CONVERSATIONS.setdefault(conversation_id, [])


def _visible_messages(history: list) -> list:
    return [
        message for message in history
        if message["role"] in ("user", "assistant") and isinstance(message["content"], str)
    ]


@app.route("/", methods=["GET"])
def index():
    return render_template("chat.html", messages=_visible_messages(_conversation()), error=None)


@app.route("/ask", methods=["POST"])
def ask():
    question = request.form.get("question", "").strip()
    history = _conversation()
    if not question:
        return render_template(
            "chat.html",
            messages=_visible_messages(history),
            error="Please enter a message.",
            question="",
        )

    run_query(q_id=None, question=question, messages=history)
    return redirect(url_for("index"))


@app.route("/new", methods=["POST"])
def new_conversation():
    old_id = session.pop("conversation_id", None)
    if old_id is not None:
        CONVERSATIONS.pop(old_id, None)
    return redirect(url_for("index"))


if __name__ == "__main__":
    app.run(debug=False)
