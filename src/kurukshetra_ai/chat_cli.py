from collections.abc import Callable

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

        # Add the user message before sending the request.
        session.add_user(user_input)

        print_fn("Assistant: ", end="", flush=True)

        completed = False

        try:
            request_messages = list(session.messages)

            events = client.stream(
                request_messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            response_parts = []

            for event in events:
                if isinstance(event, TextDelta):
                    response_parts.append(event.text)

                    # Print each chunk immediately.
                    print_fn(event.text, end="", flush=True)

                elif isinstance(event, StreamDone):
                    result = event.result

                    # Only store the assistant response after completion.
                    session.add_assistant(result.text)
                    session.last_prompt_tokens = result.input_tokens

                    completed = True

            if not completed:
                raise RuntimeError("Stream ended without a completion event.")

            print_fn()

        except LLMError as error:
            session.rollback_user()

            print_fn(f"\n\nLLM Error: {error}")
            print_fn(f"Retryable: {error.retryable}")

        except RuntimeError as error:
            session.rollback_user()
            print_fn(f"\n\nStream Error: {error}")
