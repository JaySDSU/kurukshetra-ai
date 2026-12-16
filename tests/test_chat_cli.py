from kurukshetra_ai.chat_cli import run_repl
from kurukshetra_ai.errors import LLMConnectionError
from kurukshetra_ai.models import ChatResult, StreamDone, TextDelta
from kurukshetra_ai.session import ChatSession
import kurukshetra_ai.chat_cli as chat_cli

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
    client = FakeClient(
        [
            [
                TextDelta(text="Partial "),
                TextDelta(text="response"),
            ]
        ]
    )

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

    assert session.messages == [{"role": "system", "content": session.system_prompt}]

    assert any("Stream Error" in line for line in output)

    assert not any("Input tokens:" in line for line in output)

    assert not any("TTFT:" in line for line in output)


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
    client = FakeClient(
        [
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
        ]
    )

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


def test_keyboard_interrupt_at_prompt_exits_cleanly():
    session = make_session()
    output = []

    def interrupt_input(_):
        raise KeyboardInterrupt

    run_repl(
        FakeClient([]),
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=200,
        input_fn=interrupt_input,
        print_fn=lambda *args, **kwargs: output.append(
            " ".join(str(arg) for arg in args)
        ),
    )

    assert any("Goodbye!" in line for line in output)
    assert session.messages == [{"role": "system", "content": session.system_prompt}]

def test_history_stays_within_budget_after_50_turns():
    from kurukshetra_ai.history import estimate_tokens

    num_ctx = 512
    max_tokens = 100
    margin = 50
    budget = num_ctx - max_tokens - margin

    event_batches = [
        [
            StreamDone(
                result=ChatResult(
                    text="A" * 160,
                    stop_reason="stop",
                    input_tokens=100,
                    output_tokens=40,
                    tokens_per_sec=20.0,
                    load_duration=0.5,
                )
            )
        ]
        for _ in range(50)
    ]

    client = FakeClient(event_batches)
    session = make_session()

    inputs = iter(
        [f"Question {i}: " + ("B" * 160) for i in range(50)]
        + ["/exit"]
    )

    run_repl(
        client,
        session,
        model="llama3.2:3b",
        temperature=0.7,
        max_tokens=max_tokens,
        num_ctx=num_ctx,
        margin=margin,
        input_fn=lambda _: next(inputs),
        print_fn=lambda *args, **kwargs: None,
    )

    # 1. Every API request must start with the system prompt.
    for request in client.received_messages:
        assert request[0] == {
            "role": "system",
            "content": session.system_prompt,
        }

    # 2. Every API request must stay within the token budget.
    for request in client.received_messages:
        estimated_tokens = sum(
            estimate_tokens(message) for message in request
        )
        assert estimated_tokens <= budget

    # 3. All 50 requests must have been made.
    assert len(client.received_messages) == 50

    # 4. Full session history must remain intact.
    assert len(session.messages) == 101

    # 5. Session history must retain its system prompt.
    assert session.messages[0] == {
        "role": "system",
        "content": session.system_prompt,
    }

    # 6. The latest assistant response must be retained.
    assert session.messages[-1] == {
        "role": "assistant",
        "content": "A" * 160,
    }




def test_main_loads_config_creates_client_and_starts_repl(monkeypatch):
    calls = {}

    class FakeClient:
        def __init__(self, *, base_url, timeout):
            calls["base_url"] = base_url
            calls["timeout"] = timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    def fake_run_repl(client, session, **kwargs):
        calls["client"] = client
        calls["session"] = session
        calls["repl_kwargs"] = kwargs

    monkeypatch.setattr(
        chat_cli,
        "load_dotenv",
        lambda: calls.update({"dotenv_loaded": True}),
        raising=False,
    )

    monkeypatch.setattr(
        chat_cli,
        "get_config",
        lambda: {
            "base_url": "http://localhost:11434",
            "model": "llama3.2:3b",
        },
        raising=False,
    )

    monkeypatch.setattr(
        chat_cli,
        "OllamaClient",
        FakeClient,
        raising=False,
    )

    monkeypatch.setattr(
        chat_cli,
        "run_repl",
        fake_run_repl,
    )

    chat_cli.main([])

    assert calls["dotenv_loaded"] is True
    assert calls["base_url"] == "http://localhost:11434"
    assert isinstance(calls["client"], FakeClient)
    assert calls["repl_kwargs"]["model"] == "llama3.2:3b"