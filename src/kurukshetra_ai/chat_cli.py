from collections.abc import Callable
import time

from kurukshetra_ai.errors import LLMError
from kurukshetra_ai.models import StreamDone, TextDelta
from kurukshetra_ai.session import ChatSession


def run_repl(
    client,
    session: ChatSession,
    *,
    model: str,
    temperature: float,
    max_tokens: int,
    input_fn: Callable = input,
    print_fn: Callable = print,
    clock_fn: Callable = time.perf_counter,
) -> None:
    print_fn("Chat started. Type /exit to quit, /reset to clear history.")

    while True:
        try:
            user_input = input_fn("\nYou: ")
        except EOFError:
            print_fn("\nGoodbye!")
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
            request_messages = [message.copy() for message in session.messages]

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
