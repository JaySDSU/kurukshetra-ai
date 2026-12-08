
import httpx

from kurukshetra_ai.config import OLLAMA_CHAT_URL
from kurukshetra_ai.models import ChatResult
from kurukshetra_ai.errors import (
    LLMConnectionError,
    LLMTimeoutError,
    LLMHTTPError,
    LLMResponseError,
)


class OllamaClient:
    """Reusable Ollama client with dependency injection."""

    def __init__(
        self,
        base_url: str,
        timeout: httpx.Timeout,
        http_client: httpx.Client | None = None,
    ):
        self._owns_client = http_client is None

        if self._owns_client:
            self.http_client = httpx.Client(
                base_url=base_url,
                timeout=timeout,
            )
        else:
            self.http_client = http_client

    def close(self):
        if self._owns_client:
            self.http_client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> ChatResult:

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        try:
            response = self.http_client.post(
                OLLAMA_CHAT_URL,
                json=payload,
            )
            response.raise_for_status()

        except httpx.TimeoutException as error:
            raise LLMTimeoutError(
                "Ollama request timed out."
            ) from error

        except httpx.ConnectError as error:
            raise LLMConnectionError(
                "Cannot connect to Ollama. "
                "Make sure Ollama is running."
            ) from error

        except httpx.HTTPStatusError as error:
            raise LLMHTTPError(
                status=error.response.status_code,
                body=error.response.text,
            ) from error

        except httpx.RequestError as error:
            raise LLMConnectionError(
                f"Ollama request failed: {error}"
            ) from error

        try:
            result = response.json()

        except ValueError as error:
            raise LLMResponseError(
                "Ollama returned invalid JSON."
            ) from error

        if not isinstance(result, dict):
            raise LLMResponseError(
                "Ollama returned an unexpected response."
            )

        message = result.get("message")

        if not isinstance(message, dict):
            raise LLMResponseError(
                "Ollama response is missing message."
            )

        assistant_text = message.get("content")

        if not isinstance(assistant_text, str):
            raise LLMResponseError(
                "Ollama response is missing valid message content."
            )

        input_tokens = result.get("prompt_eval_count", 0)
        output_tokens = result.get("eval_count", 0)

        eval_duration = (
            result.get("eval_duration", 0)
            / 1_000_000_000
        )

        load_duration = (
            result.get("load_duration", 0)
            / 1_000_000_000
        )

        tokens_per_sec = (
            output_tokens / eval_duration
            if eval_duration > 0
            else 0.0
        )

        return ChatResult(
            text=assistant_text,
            stop_reason=result.get("done_reason"),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            tokens_per_sec=tokens_per_sec,
            load_duration=load_duration,
        )
