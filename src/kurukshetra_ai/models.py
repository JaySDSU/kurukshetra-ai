
from dataclasses import dataclass


@dataclass
class ChatResult:
    """
    Standardized response returned by the LLM client.
    """

    text: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    tokens_per_sec: float
