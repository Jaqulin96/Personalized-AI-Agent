"""Centralized configuration for the Personalized AI Agent."""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DOCUMENTS_DIR = os.path.join(DATA_DIR, "documents")
SQLITE_DB_PATH = os.path.join(DATA_DIR, "local_agent.db")
DUCKDB_PATH = os.path.join(DATA_DIR, "local_agent.duckdb")
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_db")


def _load_dotenv(env_path=None):
    """Lightweight .env loader (no python-dotenv dependency required)."""
    path = env_path or os.path.join(BASE_DIR, ".env")
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


_load_dotenv()


def get_default_config():
    """Return runtime defaults resolved from environment variables."""
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        default_provider = "gemini"
    elif os.environ.get("OPENAI_API_KEY"):
        default_provider = "openai"
    elif os.environ.get("ANTHROPIC_API_KEY"):
        default_provider = "claude"
    else:
        default_provider = "local_grounded"

    return {
        "llm_provider": os.environ.get("LLM_PROVIDER", default_provider),
        "gemini_api_key": os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", ""),
        "gemini_model": os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
        "openai_api_key": os.environ.get("OPENAI_API_KEY", ""),
        "openai_model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        "openai_base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "anthropic_api_key": os.environ.get("ANTHROPIC_API_KEY", ""),
        "anthropic_model": os.environ.get("ANTHROPIC_MODEL", "claude-3-5-sonnet-20241022"),
        "custom_base_url": os.environ.get("CUSTOM_BASE_URL", "http://localhost:11434/v1"),
        "custom_model": os.environ.get("CUSTOM_MODEL", "llama3.1"),
        "custom_api_key": os.environ.get("CUSTOM_API_KEY", ""),
        "db_backend": os.environ.get("DB_BACKEND", "auto"),  # auto | sqlite | duckdb | chroma
        "top_k": int(os.environ.get("RAG_TOP_K", "6")),
        "calendly_api_key": os.environ.get("CALENDLY_API_KEY") or os.environ.get("CALENDLY_TOKEN", ""),
        "calendly_event_url": os.environ.get("CALENDLY_EVENT_URL", ""),
        "port": int(os.environ.get("PORT", "5050")),
        "host": os.environ.get("HOST", "127.0.0.1"),
    }


os.makedirs(DOCUMENTS_DIR, exist_ok=True)
