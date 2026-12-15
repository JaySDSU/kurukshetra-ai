from collections.abc import Callable


Message = dict[str, str]


def estimate_tokens(message: Message) -> int:
    """
    Estimate the token count for one message.

    Uses approximately 4 characters per token,
    plus 4 tokens for message overhead.
    """
    content = message.get("content", "")

    content_tokens = (len(content) + 3) // 4

    return max(1, content_tokens) + 4


def trim_history(
    messages: list[Message],
    budget: int,
    *,
    target_ratio: float = 0.7,
    count: Callable[[Message], int] = estimate_tokens,
) -> list[Message]:
    """
    Trim conversation history while preserving:
    - The system prompt.
    - Complete user/assistant pairs.
    - The newest user message.

    Returns a new list and never mutates the original.
    """
    if budget <= 0:
        raise ValueError("budget must be positive")

    if not 0 < target_ratio <= 1:
        raise ValueError("target_ratio must be between 0 and 1")

    trimmed = list(messages)

    total_tokens = sum(count(message) for message in trimmed)

    # No trimming required.
    if total_tokens <= budget:
        return trimmed

    # Leave some headroom instead of trimming to the exact limit.
    target_budget = budget * target_ratio

    # The first system message is protected.
    system_offset = 1 if trimmed and trimmed[0].get("role") == "system" else 0

    while total_tokens > target_budget:
        # Find the newest user message so it is never removed.
        newest_user_index = next(
            (
                i
                for i in range(len(trimmed) - 1, -1, -1)
                if trimmed[i].get("role") == "user"
            ),
            None,
        )

        # Find the oldest complete user/assistant pair.
        pair_index = None

        for i in range(system_offset, len(trimmed) - 1):
            is_user = trimmed[i].get("role") == "user"
            is_assistant = trimmed[i + 1].get("role") == "assistant"

            if is_user and is_assistant and i != newest_user_index:
                pair_index = i
                break

        # No safely removable pair remains.
        if pair_index is None:
            break

        # Remove both messages together.
        removed_pair = trimmed[pair_index : pair_index + 2]

        total_tokens -= sum(count(message) for message in removed_pair)

        del trimmed[pair_index : pair_index + 2]

    return trimmed
