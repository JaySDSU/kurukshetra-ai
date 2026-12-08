
import os


def get_config():
    return {
        "base_url": os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ),
        "model": os.getenv(
            "OLLAMA_MODEL",
            "llama3.2:3b",
        ),
    }


OLLAMA_CHAT_URL = "/api/chat"

DEFAULT_PROMPT = "Explain what an LLM is in simple terms."
