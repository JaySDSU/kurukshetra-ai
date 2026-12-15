from kurukshetra_ai.history import trim_history


def make_message(role: str, content: str) -> dict[str, str]:
    """Create a conversation message."""
    return {"role": role, "content": content}


def count_characters(message: dict[str, str]) -> int:
    """Deterministic token-count substitute for testing."""
    return len(message["content"])


def test_history_under_budget_is_unchanged():
    messages = [
        make_message("system", "System"),
        make_message("user", "Hello"),
        make_message("assistant", "Hi there!"),
    ]

    result = trim_history(
        messages,
        budget=100,
        count=count_characters,
    )

    assert result == messages
    assert result is not messages  # Must return a new list.


def test_system_prompt_survives_trimming():
    messages = [
        make_message("system", "S" * 10),
        make_message("user", "U" * 20),
        make_message("assistant", "A" * 20),
        make_message("user", "U" * 20),
        make_message("assistant", "A" * 20),
    ]

    result = trim_history(
        messages,
        budget=80,
        count=count_characters,
    )

    assert result[0] == messages[0]
    assert result[0]["role"] == "system"
    assert len(result) < len(messages)


def test_oldest_user_assistant_pair_is_removed_first():
    messages = [
        make_message("system", "S" * 10),
        make_message("user", "U" * 20),
        make_message("assistant", "A" * 20),
        make_message("user", "V" * 20),
        make_message("assistant", "B" * 20),
        make_message("user", "N" * 20),
    ]

    result = trim_history(
        messages,
        budget=100,
        count=count_characters,
    )

    expected = [
        messages[0],
        messages[3],
        messages[4],
        messages[5],
    ]

    assert result == expected

    # No user/assistant pair was split.
    assert result[1]["role"] == "user"
    assert result[2]["role"] == "assistant"


def test_huge_newest_user_message_is_preserved():
    messages = [
        make_message("system", "S" * 10),
        make_message("user", "U" * 20),
        make_message("assistant", "A" * 20),
        make_message("user", "N" * 200),
    ]

    result = trim_history(
        messages,
        budget=50,
        count=count_characters,
    )

    assert result == [
        messages[0],
        messages[-1],
    ]

    assert result[0]["role"] == "system"
    assert result[-1]["role"] == "user"
