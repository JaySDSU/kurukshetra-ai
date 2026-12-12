
import json
from typing import Iterator

import httpx

from kurukshetra_ai.config import OLLAMA_CHAT_URL
from kurukshetra_ai.errors import (
    LLMConnectionError,
    LLMHTTPError,
    LLMResponseError,
    LLMStreamError,
    LLMTimeoutError,
)
from kurukshetra_ai.models import (
    ChatResult,
    StreamDone,
    StreamEvent,
    TextDelta,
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
        """Close only clients created by this instance."""
        if self._owns_client:
            self.http_client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _raise_for_status(
        self,
        response: httpx.Response,
    ) -> None:
        """Raise a typed HTTP error, preserving the response body."""
        try:
            response.raise_for_status()

        except httpx.HTTPStatusError as exc:
            body = response.read().decode(
                response.encoding or "utf-8",
                errors="replace",
            )

            raise LLMHTTPError(
                status=response.status_code,
                body=body,
            ) from exc

    def _raise_transport_error(
        self,
        error: httpx.RequestError,
    ) -> None:
        """Convert HTTPX transport errors into application errors."""
        if isinstance(error, httpx.TimeoutException):
            raise LLMTimeoutError(
                "Ollama request timed out."
            ) from error

        if isinstance(error, httpx.ConnectError):
            raise LLMConnectionError(
                "Cannot connect to Ollama. "
                "Make sure Ollama is running."
            ) from error

        raise LLMConnectionError(
            f"Ollama request failed: {error}"
        ) from error

    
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
            self._raise_for_status(response)

        except httpx.RequestError as error:
            self._raise_transport_error(error)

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

        eval_duration = result.get("eval_duration", 0) / 1_000_000_000
        load_duration = result.get("load_duration", 0) / 1_000_000_000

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


    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> Iterator[StreamEvent]:

        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        text_parts: list[str] = []
        received_data = False

        try:
            # Keep the response open for the entire iteration.
            with self.http_client.stream(
                "POST",
                OLLAMA_CHAT_URL,
                json=payload,
            ) as response:

                # Must happen inside the with block because
                # the streamed response body is not yet buffered.
                self._raise_for_status(response)

                for line in response.iter_lines():

                    if not line:
                        continue

                    received_data = True

                    try:
                        chunk = json.loads(line)

                    except ValueError as error:
                        raise LLMResponseError(
                            "Ollama returned invalid streaming JSON."
                        ) from error

                    if not isinstance(chunk, dict):
                        raise LLMResponseError(
                            "Ollama returned an unexpected stream chunk."
                        )

                    # Provider errors must be checked before
                    # looking for the normal message object.
                    if "error" in chunk:
                        raise LLMStreamError(
                            message=(
                                f"Ollama streaming error: "
                                f"{chunk['error']}"
                            ),
                            partial_text="".join(text_parts),
                        )

                    message = chunk.get("message")

                    if not isinstance(message, dict):
                        raise LLMResponseError(
                            "Streaming chunk is missing message."
                        )

                    content = message.get("content")

                    if not isinstance(content, str):
                        raise LLMResponseError(
                            "Streaming chunk has invalid content."
                        )

                    if content:
                        text_parts.append(content)
                        yield TextDelta(text=content)

                    if chunk.get("done") is True:

                        eval_count = chunk.get(
                            "eval_count", 0
                        )

                        prompt_eval_count = chunk.get(
                            "prompt_eval_count", 0
                        )

                        eval_duration = (
                            chunk.get("eval_duration", 0)
                            / 1_000_000_000
                        )

                        load_duration = (
                            chunk.get("load_duration", 0)
                            / 1_000_000_000
                        )

                        tokens_per_sec = (
                            eval_count / eval_duration
                            if eval_duration > 0
                            else 0.0
                        )

                        result = ChatResult(
                            text="".join(text_parts),
                            stop_reason=chunk.get("done_reason"),
                            input_tokens=prompt_eval_count,
                            output_tokens=eval_count,
                            tokens_per_sec=tokens_per_sec,
                            load_duration=load_duration,
                        )

                        yield StreamDone(result=result)
                        return

            # The server closed the stream without completion.
            raise LLMResponseError(
                "Ollama stream ended without a done=True chunk."
            )

        except httpx.RequestError as error:

            # Once data has arrived, a transport failure means
            # the generated response is incomplete.
            if received_data:
                raise LLMStreamError(
                    message=(
                        "Ollama stream was interrupted "
                        "before completion."
                    ),
                    partial_text="".join(text_parts),
                ) from error

            self._raise_transport_error(error)
