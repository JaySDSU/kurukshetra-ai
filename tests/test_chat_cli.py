from kurukshetra_ai.chat_cli import run_repl
from kurukshetra_ai.errors import LLMConnectionError
from kurukshetra_ai.models import ChatResult, StreamDone, TextDelta
from kurukshetra_ai.session import ChatSession


class FakeClient:
    def __init__(self, event_batches):
        self.event_batches = event_batches
        self.received_messages = []

    def stream(self, messages, *, model, temperature, max_tokens):
        self.received_messages.append([message for message in messages])

        events = self.event_batches.pop(0)

        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event


def make_result(text="Hello!", input_tokens=20):
    return ChatResult(
        text=text,
        stop_reason="stop",
        input_tokens=input_tokens,
        output_tokens=5,
        tokens_per_sec=30.0,
        load_duration=0.5,
    )


def make_session():
    return ChatSession(system_prompt="You are a helpful assistant.")


def test_successful_response_is_saved():
    client = FakeClient(
        [
            [
                TextDelta(text="Hello"),
                TextDelta(text=" there!"),
                StreamDone(result=make_result("Hello there!")),
            ]
        ]
    )
    session = make_session()
    inputs = iter(["Hi", "/exit"])

    run_repl(
        client,
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=lambda _: next(inputs),
        print_fn=lambda *args, **kwargs: None,
    )

    assert session.messages == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there!"},
    ]
    assert session.last_prompt_tokens == 20


def test_conversation_history_is_sent_to_next_request():
    client = FakeClient(
        [
            [
                StreamDone(result=make_result("First answer")),
            ],
            [
                StreamDone(result=make_result("Second answer")),
            ],
        ]
    )
    session = make_session()
    inputs = iter(["First question", "Second question", "/exit"])

    run_repl(
        client,
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=lambda _: next(inputs),
        print_fn=lambda *args, **kwargs: None,
    )

    second_request = client.received_messages[1]

    assert second_request == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Second question"},
    ]


def test_reset_clears_history_but_preserves_system_prompt():
    client = FakeClient(
        [
            [
                StreamDone(result=make_result("An answer")),
            ]
        ]
    )
    session = make_session()
    inputs = iter(["A question", "/reset", "/exit"])

    run_repl(
        client,
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=lambda _: next(inputs),
        print_fn=lambda *args, **kwargs: None,
    )

    assert session.messages == [
        {"role": "system", "content": "You are a helpful assistant."}
    ]


def test_exit_does_not_send_a_request():
    client = FakeClient([])
    session = make_session()

    run_repl(
        client,
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=lambda _: "/exit",
        print_fn=lambda *args, **kwargs: None,
    )

    assert client.received_messages == []


def test_api_error_rolls_back_failed_user_message():
    client = FakeClient(
        [
            [
                LLMConnectionError("Cannot connect to Ollama"),
            ]
        ]
    )
    session = make_session()
    inputs = iter(["Question that fails", "/exit"])

    run_repl(
        client,
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=lambda _: next(inputs),
        print_fn=lambda *args, **kwargs: None,
    )

    assert session.messages == [
        {"role": "system", "content": "You are a helpful assistant."}
    ]
