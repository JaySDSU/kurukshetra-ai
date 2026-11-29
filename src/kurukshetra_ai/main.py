
from kurukshetra_ai.config import OLLAMA_MODEL

from kurukshetra_ai.client import (
    chat,
    close_client
)


def main():

    print("\n===================================")
    print("   KURUKSHETRA AI")
    print("   First Reusable LLM Client")
    print("===================================\n")

    # Conversation messages
    messages = [
        {
            "role": "user",
            "content": (
                "Explain what an LLM is "
                "in simple terms."
            )
        }
    ]

    try:

        # Call reusable LLM client
        result = chat(
            messages,
            model=OLLAMA_MODEL,
            temperature=0.7,
            max_tokens=200
        )

        # Display response
        print("========== LLM RESPONSE ==========\n")

        print(result.text)

        # Display performance metrics
        print("\n========== PERFORMANCE ==========\n")

        print(f"Model: {OLLAMA_MODEL}")

        print(f"Stop reason: {result.stop_reason}")

        print(f"Input tokens: {result.input_tokens}")

        print(f"Output tokens: {result.output_tokens}")

        print(
            f"Tokens/sec: "
            f"{result.tokens_per_sec:.2f}"
        )

        print("\n===================================\n")

    except RuntimeError as error:

        print(f"\nLLM Error: {error}")

    finally:

        # Always release HTTP resources
        close_client()


if __name__ == "__main__":
    main()
