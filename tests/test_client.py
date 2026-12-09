
import json

import httpx
import pytest

from kurukshetra_ai.client import OllamaClient
from kurukshetra_ai.models import TextDelta, StreamDone

from kurukshetra_ai.errors import (
    LLMConnectionError,
    LLMHTTPError,
    LLMResponseError,
    LLMTimeoutError,
)


MESSAGES = [
    {"role": "user", "content": "Hello"}
]


def success_response(done_reason="stop"):
    return {
        "message": {
            "content": "Hello from Ollama!"
        },
        "done_reason": done_reason,
        "prompt_eval_count": 10,
        "eval_count": 20,
        "eval_duration": 1_000_000_000,
        "load_duration": 500_000_000,
    }


def make_client(handler):
    transport = httpx.MockTransport(handler)

    http_client = httpx.Client(
        transport=transport,
        base_url="http://test",
    )

    client = OllamaClient(
        base_url="http://test",
        timeout=httpx.Timeout(10),
        http_client=http_client,
    )

    return client


def call_chat(client):
    return client.chat(
        MESSAGES,
        model="test-model",
        temperature=0.7,
        max_tokens=100,
    )


def test_happy_path_and_payload():

    def handler(request):
        payload = json.loads(request.content)

        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        assert payload["model"] == "test-model"
        assert payload["messages"] == MESSAGES
        assert payload["stream"] is False
        assert payload["options"]["temperature"] == 0.7
        assert payload["options"]["num_predict"] == 100

        return httpx.Response(
            200,
            json=success_response(),
        )

    with make_client(handler) as client:
        result = call_chat(client)

    assert result.text == "Hello from Ollama!"
    assert result.input_tokens == 10
    assert result.output_tokens == 20
    assert result.tokens_per_sec == 20.0
    assert result.load_duration == 0.5


def test_length_response_is_successful():

    def handler(request):
        return httpx.Response(
            200,
            json=success_response("length"),
        )

    with make_client(handler) as client:
        result = call_chat(client)

    assert result.stop_reason == "length"
    assert result.text == "Hello from Ollama!"


def test_connection_refused():

    def handler(request):
        raise httpx.ConnectError(
            "Connection refused",
            request=request,
        )

    with make_client(handler) as client:
        with pytest.raises(LLMConnectionError):
            call_chat(client)


def test_read_timeout():

    def handler(request):
        raise httpx.ReadTimeout(
            "Read timed out",
            request=request,
        )

    with make_client(handler) as client:
        with pytest.raises(LLMTimeoutError):
            call_chat(client)


def test_http_500_is_retryable():

    def handler(request):
        return httpx.Response(
            500,
            text="Internal Server Error",
        )

    with make_client(handler) as client:
        with pytest.raises(LLMHTTPError) as exc:
            call_chat(client)

    assert exc.value.status == 500
    assert exc.value.retryable is True


def test_http_404_is_not_retryable():

    def handler(request):
        return httpx.Response(
            404,
            text="Model not found",
        )

    with make_client(handler) as client:
        with pytest.raises(LLMHTTPError) as exc:
            call_chat(client)

    assert exc.value.status == 404
    assert exc.value.retryable is False


def test_missing_message():

    def handler(request):
        return httpx.Response(
            200,
            json={"error": "x"},
        )

    with make_client(handler) as client:
        with pytest.raises(LLMResponseError):
            call_chat(client)


def test_invalid_json():

    def handler(request):
        return httpx.Response(
            200,
            text="invalid json",
        )

    with make_client(handler) as client:
        with pytest.raises(LLMResponseError):
            call_chat(client)


def test_injected_client_stays_open():

    http_client = httpx.Client(
        base_url="http://test",
    )

    with OllamaClient(
        base_url="http://test",
        timeout=httpx.Timeout(5.0),
        http_client=http_client,
    ):
        pass

    assert not http_client.is_closed
    http_client.close()


def test_owned_client_is_closed():

    client = OllamaClient(
        base_url="http://test",
        timeout=httpx.Timeout(5.0),
    )

    http_client = client.http_client

    with client:
        pass

    assert http_client.is_closed


def make_chunk(content="", done=False, **metadata):
    return {
        "message": {
            "role": "assistant",
            "content": content,
        },
        "done": done,
        **metadata,
    }


def test_stream_returns_deltas_and_final_result():

    chunks = [
        make_chunk("Hello"),
        make_chunk(" there"),
        make_chunk("!", done=False),
        make_chunk(
            "",
            done=True,
            done_reason="stop",
            prompt_eval_count=10,
            eval_count=5,
            eval_duration=2_000_000_000,
            load_duration=500_000_000,
        ),
    ]

    body = "\n".join(
        json.dumps(chunk) for chunk in chunks
    )

    def handler(request):
        return httpx.Response(
            200,
            content=body,
            request=request,
        )

    with make_client(handler) as client:
        events = list(
            client.stream(
                [{"role": "user", "content": "Hi"}],
                model="llama3.2:3b",
                temperature=0.7,
                max_tokens=100,
            )
        )

    assert len(events) == 4

    assert events[:3] == [
        TextDelta("Hello"),
        TextDelta(" there"),
        TextDelta("!"),
    ]

    assert isinstance(events[-1], StreamDone)

    result = events[-1].result

    assert result.text == "Hello there!"
    assert result.stop_reason == "stop"
    assert result.input_tokens == 10
    assert result.output_tokens == 5
    assert result.tokens_per_sec == 2.5
    assert result.load_duration == 0.5


def test_stream_without_done_raises_response_error():

    chunks = [
        make_chunk("Hello"),
        make_chunk(" there"),
    ]

    body = "\n".join(
        json.dumps(chunk) for chunk in chunks
    )

    def handler(request):
        return httpx.Response(
            200,
            content=body,
            request=request,
        )

    with make_client(handler) as client:
        with pytest.raises(LLMResponseError):
            list(
                client.stream(
                    [{"role": "user", "content": "Hi"}],
                    model="llama3.2:3b",
                    temperature=0.7,
                    max_tokens=100,
                )
            )


def test_stream_http_500_raises_retryable_error():

    def handler(request):
        return httpx.Response(
            500,
            json={"error": "Internal server error"},
            request=request,
        )

    with make_client(handler) as client:
        with pytest.raises(LLMHTTPError) as exc_info:
            list(
                client.stream(
                    [{"role": "user", "content": "Hi"}],
                    model="llama3.2:3b",
                    temperature=0.7,
                    max_tokens=100,
                )
            )

    assert exc_info.value.retryable is True
    assert exc_info.value.status == 500
