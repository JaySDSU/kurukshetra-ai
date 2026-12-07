import argparse
from dotenv import load_dotenv

from kurukshetra_ai.config import (
    OLLAMA_MODEL,
    DEFAULT_PROMPT
)

from kurukshetra_ai.client import OllamaClient

from kurukshetra_ai.errors import LLMError


def main():

    parser = argparse.ArgumentParser(
        description="Kurukshetra AI - Ollama Client"
    )

    parser.add_argument(
        "prompt",
        nargs="?",
        default=DEFAULT_PROMPT,
        help="Prompt to send to Ollama"
    )

    parser.add_argument(
        "--model",
        default=OLLAMA_MODEL
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=200
    )

    args = parser.parse_args()

    messages = [
        {
            "role": "system",
            "content": "You are a helpful AI assistant."
        },
        {
            "role": "user",
            "content": args.prompt
        }
    ]

    try:
        with OllamaClient() as client:

            result = client.chat(
                messages,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens
            )

        print("\n========== LLM RESPONSE ==========\n")
        print(result.text)

        if result.stop_reason == "length":
            print(
                "\nWARNING: Response may be incomplete. "
                "The model reached its token limit."
            )

        print("\n========== PERFORMANCE ==========\n")

        print(f"Model: {args.model}")
        print(f"Stop reason: {result.stop_reason}")
        print(f"Input tokens: {result.input_tokens}")
        print(f"Output tokens: {result.output_tokens}")
        print(f"Model load time: {result.load_duration:.3f}s")
        print(f"Tokens/sec: {result.tokens_per_sec:.2f}")

    except LLMError as error:
        print(f"\nLLM Error: {error}")
        print(f"Retryable: {error.retryable}")


if __name__ == "__main__":
    load_dotenv()
    main()