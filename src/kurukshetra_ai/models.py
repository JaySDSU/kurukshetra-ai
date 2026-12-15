from dataclasses import dataclass


@dataclass
class Message:
    """A message in a chat."""

    role: str
    content: str


@dataclass
class ChatResult:
    """Standardized LLM response."""

    text: str
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    tokens_per_sec: float
    load_duration: float


@dataclass(frozen=True)
class TextDelta:
    """A piece of generated text received from the model."""

    text: str


@dataclass(frozen=True)
class StreamDone:
    """Final event containing the completed chat result."""

    result: ChatResult


StreamEvent = TextDelta | StreamDone
