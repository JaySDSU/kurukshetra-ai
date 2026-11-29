
import os

from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()

# Ollama configuration
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "llama3.2:3b"
)

OLLAMA_TIMEOUT = float(
    os.getenv("OLLAMA_TIMEOUT", "180")
)

# Construct API endpoint
OLLAMA_CHAT_URL = (
    f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat"
)
