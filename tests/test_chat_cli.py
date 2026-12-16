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


def test_stream_error_does_not_save_partial_response():
    client = FakeClient(
        [
            [
                TextDelta(text="Partial response"),
                LLMConnectionError("Connection lost"),
            ]
        ]
    )

    session = make_session()
    inputs = iter(["Explain AI", "/exit"])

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
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        }
    ]

def test_incomplete_stream_rolls_back_user_message():
    client = FakeClient([
        [
            TextDelta(text="Partial "),
            TextDelta(text="response"),
        ]
    ])

    session = make_session()
    inputs = iter(["Explain AI", "/exit"])
    output = []

    run_repl(
        client,
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=lambda _: next(inputs),
        print_fn=lambda *args, **kwargs: output.append(
            " ".join(str(arg) for arg in args)
        ),
    )

    assert session.messages == [
        {"role": "system", "content": session.system_prompt}
    ]

    assert any(
        "Stream Error" in line for line in output
    )

    assert not any(
        "Input tokens:" in line for line in output
    )

    assert not any(
        "TTFT:" in line for line in output
    )
    
def test_keyboard_interrupt_rolls_back_user_message():
    def interrupted_stream():
        yield TextDelta(text="Partial response")
        raise KeyboardInterrupt

    class InterruptClient:
        def stream(self, messages, *, model, temperature, max_tokens):
            return interrupted_stream()

    session = make_session()
    inputs = iter(["Explain AI", "/exit"])

    run_repl(
        InterruptClient(),
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=lambda _: next(inputs),
        print_fn=lambda *args, **kwargs: None,
    )

    assert session.messages == [
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        }
    ]


def test_keyboard_interrupt_closes_stream_generator():
    cleanup = {"closed": False}

    def interrupted_stream():
        try:
            yield TextDelta(text="Partial response")
            yield TextDelta(text="More text")
        finally:
            cleanup["closed"] = True

    class InterruptClient:
        def stream(self, messages, *, model, temperature, max_tokens):
            return interrupted_stream()

    session = make_session()
    inputs = iter(["Explain AI", "/exit"])

    def interrupt_on_text(*args, **kwargs):
        if args and args[0] == "Partial response":
            raise KeyboardInterrupt

    run_repl(
        InterruptClient(),
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=lambda _: next(inputs),
        print_fn=interrupt_on_text,
    )

    assert cleanup["closed"] is True
    assert session.messages == [
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        }
    ]

def test_repl_reports_time_to_first_token():
    client = FakeClient([
        [
            TextDelta(text="Hello"),
            TextDelta(text=" there"),
            StreamDone(
                result=ChatResult(
                    text="Hello there",
                    stop_reason="stop",
                    input_tokens=10,
                    output_tokens=2,
                    tokens_per_sec=20.0,
                    load_duration=0.5,
                )
            ),
        ]
    ])

    session = make_session()
    inputs = iter(["Explain AI", "/exit"])
    output = []

    clock_values = iter([10.0, 11.25])

    def fake_clock():
        return next(clock_values)

    def fake_print(*args, **kwargs):
        output.append(" ".join(str(arg) for arg in args))

    run_repl(
        client,
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=lambda _: next(inputs),
        print_fn=fake_print,
        clock_fn=fake_clock,
    )

    assert any("TTFT: 1.250s" in line for line in output)
    assert any("Input tokens: 10" in line for line in output)
    assert any("Output tokens: 2" in line for line in output)
    assert any("Tokens/sec: 20.00" in line for line in output)
    assert any("Model load time: 0.500s" in line for line in output)