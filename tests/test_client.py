
from unittest.mock import Mock, patch

from kurukshetra_ai.client import chat


def test_chat_returns_chat_result():

    mock_response = Mock()

    mock_response.json.return_value = {
        "message": {
            "role": "assistant",
            "content": "An LLM is an AI model."
        },
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 10,
        "eval_count": 20,
        "eval_duration": 1_000_000_000
    }

    mock_response.raise_for_status.return_value = None

    with patch(
        "kurukshetra_ai.client._http_client.post",
        return_value=mock_response
    ) as mock_post:

        result = chat(
            [{"role": "user", "content": "What is an LLM?"}],
            model="llama3.2:3b",
            temperature=0.7,
            max_tokens=200
        )

    assert result.text == "An LLM is an AI model."

    assert result.stop_reason == "stop"

    assert result.input_tokens == 10

    assert result.output_tokens == 20

    assert result.tokens_per_sec == 20.0

    # Verify the request was sent correctly.
    payload = mock_post.call_args.kwargs["json"]

    assert payload["stream"] is False
    assert payload["options"]["temperature"] == 0.7
    assert payload["options"]["num_predict"] == 200
