import os
from dotenv import load_dotenv

load_dotenv()

# ── Google Gemini (primary LLM) ────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")

# ── OpenRouter LLM (free fallback) ─────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")

# ── Groq LLM (free fallback) ───────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")

LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# ── SQLite — path for the currently uploaded database ────────────────────────────
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", "./data/uploads/active.sqlite")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "./data/uploads")
DOWNLOAD_DIR = os.getenv("DOWNLOAD_DIR", "./data/downloads")

# ── Qdrant Cloud ─────────────────────────────────────────────────────────────────
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "schema_store")

# ── Agent ──────────────────────────────────────────────────────────────────────
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
SCHEMA_CHUNKS_TO_RETRIEVE = int(os.getenv("SCHEMA_CHUNKS_TO_RETRIEVE", "6"))
