
import json
import time
import urllib.request
import urllib.error


# --------------------------------------------------
# Configuration
# --------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "llama3.2:3b"

USER_PROMPT = "Explain what an LLM is in simple terms."


# --------------------------------------------------
# Build HTTP request
# --------------------------------------------------

def build_request(stream: bool) -> urllib.request.Request:

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": USER_PROMPT
            }
        ],
        "stream": stream
    }

    # Convert Python dictionary into JSON string,
    # then encode it into bytes.
    json_data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        url=OLLAMA_URL,
        data=json_data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    return request


# --------------------------------------------------
# Checkpoint A: Non-streaming request
# --------------------------------------------------

def non_streaming_call():

    print("\n========== NON-STREAMING ==========\n")

    request = build_request(stream=False)

    start_time = time.perf_counter()

    try:
        with urllib.request.urlopen(
            request,
            timeout=180
        ) as response:

            # Read complete HTTP response
            response_body = response.read()

            # Parse JSON bytes into Python dictionary
            result = json.loads(response_body)

        total_time = time.perf_counter() - start_time

        assistant_message = result["message"]["content"]

        print("LLM Response:")
        print(assistant_message)

        print(f"\nHTTP Status: {response.status}")
        print(f"Total Latency: {total_time:.3f} seconds")

        print("\nToken Usage:")
        print(f"Input tokens: {result.get('prompt_eval_count')}")
        print(f"Output tokens: {result.get('eval_count')}")

    except urllib.error.HTTPError as error:
        print(f"HTTP Error: {error.code}")
        print(error.read().decode("utf-8", errors="replace"))

    except urllib.error.URLError as error:
        print(f"Connection Error: {error.reason}")


# --------------------------------------------------
# Checkpoint B + C: Streaming and metrics
# --------------------------------------------------

def streaming_call():

    print("\n========== STREAMING ==========\n")

    request = build_request(stream=True)

    start_time = time.perf_counter()

    first_token_time = None
    assistant_response = ""

    final_metrics = {}

    try:
        with urllib.request.urlopen(
            request,
            timeout=180
        ) as response:

            print("LLM Response:\n")

            # Read response one line at a time.
            for line in response:

                # Ignore empty lines.
                if not line.strip():
                    continue

                # Parse one NDJSON object.
                chunk = json.loads(line)

                # Extract generated text.
                message = chunk.get("message", {})
                content = message.get("content", "")

                if content:

                    # Capture time when first text arrives.
                    if first_token_time is None:
                        first_token_time = time.perf_counter()

                    assistant_response += content

                    # Print immediately instead of waiting.
                    print(content, end="", flush=True)

                # Capture final metrics.
                if chunk.get("done"):

                    final_metrics = chunk

        end_time = time.perf_counter()

        total_latency = end_time - start_time

        print("\n\n========== PERFORMANCE ==========\n")

        if first_token_time is not None:
            ttft = first_token_time - start_time
            print(f"TTFT: {ttft:.3f} seconds")
        else:
            print("TTFT: No text received")

        print(f"Total Latency: {total_latency:.3f} seconds")

        # Ollama reports these durations in nanoseconds.
        prompt_tokens = final_metrics.get(
            "prompt_eval_count", 0
        )

        output_tokens = final_metrics.get(
            "eval_count", 0
        )

        eval_duration = final_metrics.get(
            "eval_duration", 0
        )

        generation_seconds = eval_duration / 1_000_000_000

        tokens_per_second = (
            output_tokens / generation_seconds
            if generation_seconds > 0
            else 0
        )

        print(f"Input Tokens: {prompt_tokens}")
        print(f"Output Tokens: {output_tokens}")

        print(
            f"Generation Duration: "
            f"{generation_seconds:.3f} seconds"
        )

        print(
            f"Tokens Per Second: "
            f"{tokens_per_second:.2f}"
        )

        print("\n==================================")

    except urllib.error.HTTPError as error:
        print(f"HTTP Error: {error.code}")
        print(error.read().decode("utf-8", errors="replace"))

    except urllib.error.URLError as error:
        print(f"Connection Error: {error.reason}")

    except json.JSONDecodeError as error:
        print(f"Invalid NDJSON response: {error}")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("Kurukshetra AI - First LLM Integration")

    non_streaming_call()

    streaming_call()
