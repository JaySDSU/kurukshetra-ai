from dataclasses import dataclass


@dataclass
class ChatResult:
    """Standardized LLM response."""

    text: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    tokens_per_sec: float
    load_duration: float