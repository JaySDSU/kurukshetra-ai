class LLMError(Exception):
    """Base exception for LLM client failures."""

    retryable = False


class LLMConnectionError(LLMError):
    """Connection-related failure."""

    retryable = True


class LLMTimeoutError(LLMError):
    """Request timeout."""

    retryable = True


class LLMHTTPError(LLMError):
    """HTTP error returned by the provider."""

    def __init__(self, status: int, body: str):
        self.status = status
        self.body = body

        super().__init__(
            f"LLM HTTP error {status}: {body}"
        )

    @property
    def retryable(self) -> bool:
        return self.status in {
            408, 409, 429,
            500, 502, 503, 504
        }


class LLMResponseError(LLMError):
    """Invalid or malformed provider response."""

class LLMStreamError(LLMError):
    """A stream failed after streaming began."""

    retryable = True

    def __init__(self, message: str, partial_text: str):
        self.partial_text = partial_text
        super().__init__(message)
