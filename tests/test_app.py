"""Tests for the Streamlit screen (app.py), run without opening a browser."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from chatbot.response import FAQChatbot

APP_FILE = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app():
    """Start a fresh copy of the app for each test."""
    test_app = AppTest.from_file(APP_FILE, default_timeout=60)
    test_app.run()
    return test_app


def test_app_starts_without_errors(app):
    assert not app.exception
    assert "FAQ Chatbot" in app.title[0].value


def test_typed_question_gets_answer(app):
    app.chat_input[0].set_value("What is Python?").run()
    messages = app.session_state["messages"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert "popular programming language" in messages[1]["content"]
    assert not app.exception


def test_unrelated_question_gets_fallback(app):
    app.chat_input[0].set_value("how do I cook pasta").run()
    messages = app.session_state["messages"]
    assert messages[1]["reply"]["status"] == "fallback"


def test_chat_history_keeps_growing(app):
    app.chat_input[0].set_value("What is Python?").run()
    app.chat_input[0].set_value("What is Git?").run()
    assert len(app.session_state["messages"]) == 4


def test_suggestion_button_works(app):
    suggestion = FAQChatbot().suggested_questions(count=4)[0]
    button = next(b for b in app.button if b.label == suggestion)
    button.click().run()
    messages = app.session_state["messages"]
    assert messages[0]["content"] == suggestion
    assert messages[1]["reply"]["status"] == "answer"


def test_clear_chat_button_empties_history(app):
    app.chat_input[0].set_value("What is Python?").run()
    clear_button = next(b for b in app.button if "Clear chat" in b.label)
    clear_button.click().run()
    assert app.session_state["messages"] == []