import httpx

from kurukshetra_ai.config import (
    OLLAMA_CHAT_URL,
    OLLAMA_TIMEOUT
)

from kurukshetra_ai.models import ChatResult


# --------------------------------------------------
# HTTP Client
# --------------------------------------------------

# Reusable HTTP client with connection pooling.
# The application will close this client when exiting.

_http_client = httpx.Client(
    timeout=OLLAMA_TIMEOUT
)


# --------------------------------------------------
# Chat Function
# --------------------------------------------------

def chat(
    messages: list[dict[str, str]],
    *,
    model: str,
    temperature: float,
    max_tokens: int
) -> ChatResult:
    """
    Send a non-streaming chat request to Ollama.

    Args:
        messages: Conversation history.
        model: Ollama model name.
        temperature: Controls response randomness.
        max_tokens: Maximum generated tokens.

    Returns:
        ChatResult containing response and metrics.
    """

    # 1. Construct request payload
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens
        }
    }

    # 2. Send HTTP request
    try:
        response = _http_client.post(
            OLLAMA_CHAT_URL,
            json=payload
        )

        response.raise_for_status()

    except httpx.ConnectError as error:
        raise RuntimeError(
            "Cannot connect to Ollama. "
            "Make sure Ollama is running."
        ) from error

    except httpx.TimeoutException as error:
        raise RuntimeError(
            "Ollama request timed out."
        ) from error

    except httpx.HTTPStatusError as error:
        raise RuntimeError(
            f"Ollama HTTP error "
            f"{error.response.status_code}: "
            f"{error.response.text}"
        ) from error

    # 3. Parse JSON response
    result = response.json()

    # 4. Extract assistant response
    assistant_text = (
        result.get("message", {}).get("content", "")
    )

    # 5. Extract token statistics
    input_tokens = result.get(
        "prompt_eval_count", 0
    )

    output_tokens = result.get(
        "eval_count", 0
    )

    # 6. Extract generation duration
    eval_duration = result.get(
        "eval_duration", 0
    )

    # Ollama reports duration in nanoseconds.
    generation_seconds = (
        eval_duration / 1_000_000_000
    )

    # 7. Calculate generation throughput
    tokens_per_sec = (
        output_tokens / generation_seconds
        if generation_seconds > 0
        else 0.0
    )

    # 8. Return standardized result
    return ChatResult(
        text=assistant_text,
        stop_reason=result.get("done_reason"),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        tokens_per_sec=tokens_per_sec
    )


# --------------------------------------------------
# Cleanup
# --------------------------------------------------

def close_client():
    """
    Close the reusable HTTP client.
    """

    _http_client.close()
