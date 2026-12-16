from collections.abc import Callable
import time
import argparse
import httpx
from kurukshetra_ai.history import trim_history
from kurukshetra_ai.errors import LLMError
from kurukshetra_ai.models import StreamDone, TextDelta
from kurukshetra_ai.session import ChatSession
from kurukshetra_ai.client import OllamaClient
from kurukshetra_ai.config import get_config


from dotenv import load_dotenv


def run_repl(
    client,
    session: ChatSession,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    num_ctx: int = 8192,
    margin: int = 500,
    input_fn: Callable = input,
    print_fn: Callable = print,
    clock_fn: Callable = time.perf_counter,
) -> None:
    print_fn("Chat started. Type /exit to quit, /reset to clear history.")

    while True:
        try:
            user_input = input_fn("\nYou: ")

        except EOFError:
            # stdin was closed; exit gracefully.
            print_fn("\nGoodbye!")
            break

        except KeyboardInterrupt:
            # User pressed Ctrl+C at the input prompt.
            try:
                print_fn("\nGoodbye!")
            except KeyboardInterrupt:
                pass
            break

        user_input = user_input.strip()

        if not user_input:
            continue

        if user_input == "/exit":
            print_fn("Goodbye!")
            break

        if user_input == "/reset":
            session.reset()
            print_fn("Conversation history cleared.")
            continue

        session.add_user(user_input)

        print_fn("Assistant: ", end="", flush=True)

        events = None
        completed = False
        request_start = clock_fn()
        first_token_time = None

        try:
            budget = num_ctx - max_tokens - margin

            request_messages = trim_history(
                session.messages,
                budget,
            )

            request_messages = [
                message.copy() for message in request_messages
            ]
            events = client.stream(
                request_messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            for event in events:
                if isinstance(event, TextDelta):
                    if first_token_time is None:
                        first_token_time = clock_fn()
                    print_fn(event.text, end="", flush=True)

                elif isinstance(event, StreamDone):
                    result = event.result
                    session.add_assistant(result.text)
                    session.last_prompt_tokens = result.input_tokens
                    completed = True
                    if first_token_time is not None:
                        ttft = first_token_time - request_start
                        print_fn(f"\nTTFT: {ttft:.3f}s")
                    else:
                        print_fn("\nTTFT: N/A (no text received)")
                    print_fn(f"\nInput tokens: {result.input_tokens}")
                    print_fn(f"Output tokens: {result.output_tokens}")
                    print_fn(f"Tokens/sec: {result.tokens_per_sec:.2f}")
                    print_fn(f"Model load time: {result.load_duration:.3f}s")

            if not completed:
                raise RuntimeError("Stream ended without a completion event.")

            print_fn()

        except KeyboardInterrupt:
            session.rollback_user()
            print_fn("\n\n[Generation interrupted]")

        except LLMError as error:
            session.rollback_user()
            print_fn(f"\n\nLLM Error: {error}")
            print_fn(f"Retryable: {error.retryable}")

        except RuntimeError as error:
            session.rollback_user()
            print_fn(f"\n\nStream Error: {error}")

        finally:
            if events is not None:
                events.close()

def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    config = get_config()

    parser = argparse.ArgumentParser(
        description="Kurukshetra AI - Interactive Chat"
    )

    parser.add_argument("--model", default=config["model"])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--margin", type=int, default=500)

    args = parser.parse_args(argv)

    session = ChatSession(
        system_prompt="You are a helpful AI assistant."
    )

    timeout = httpx.Timeout(
        connect=3,
        read=120,
        write=10,
        pool=5,
    )

    try:
        with OllamaClient(
            base_url=config["base_url"],
            timeout=timeout,
        ) as client:
            run_repl(
                client,
                session,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                num_ctx=args.num_ctx,
                margin=args.margin,
            )

    except LLMError as error:
        print(f"\nLLM Error: {error}")
        print(f"Retryable: {error.retryable}")


if __name__ == "__main__":
    main()