import pytest

from kurukshetra_ai.session import ChatSession


def test_session_starts_with_system_prompt():
    session = ChatSession(system_prompt="You are a helpful assistant.")

    assert session.messages == [
        {"role": "system", "content": "You are a helpful assistant."}
    ]


def test_add_user_and_assistant_messages():
    session = ChatSession(system_prompt="You are helpful.")

    session.add_user("What is Python?")
    session.add_assistant("Python is a programming language.")

    assert session.messages == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "What is Python?"},
        {
            "role": "assistant",
            "content": "Python is a programming language.",
        },
    ]


def test_rollback_user_removes_latest_user_message():
    session = ChatSession(system_prompt="You are helpful.")

    session.add_user("First question")
    session.add_assistant("First answer")
    session.add_user("Second question")

    session.rollback_user()

    assert session.messages == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
    ]


def test_rollback_user_does_not_remove_completed_turn():
    session = ChatSession(system_prompt="You are helpful.")

    session.add_user("Question")
    session.add_assistant("Answer")

    session.rollback_user()

    assert session.messages == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Question"},
        {"role": "assistant", "content": "Answer"},
    ]


def test_reset_preserves_system_prompt_and_clears_history():
    session = ChatSession(system_prompt="You are helpful.")

    session.add_user("Question")
    session.add_assistant("Answer")
    session.last_prompt_tokens = 150

    session.reset()

    assert session.messages == [{"role": "system", "content": "You are helpful."}]
    assert session.last_prompt_tokens is None
