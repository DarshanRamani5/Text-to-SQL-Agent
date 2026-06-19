import os
from dotenv import load_dotenv

load_dotenv()

# ── Google Gemini (primary LLM) ────────────────────────────────────────────────
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# ── OpenRouter LLM (free fallback) ─────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

# Default free model on OpenRouter (used only as fallback if Gemini fails)
LLM_MODEL = os.getenv("LLM_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# ── SQLite — just a file path, no server or Docker needed ──────────────────────
SQLITE_DB_PATH = os.getenv("SQLITE_DB_PATH", "./data/chinook.sqlite")

# ── ChromaDB ───────────────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "schema_store")

# ── Agent ──────────────────────────────────────────────────────────────────────
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
SCHEMA_CHUNKS_TO_RETRIEVE = int(os.getenv("SCHEMA_CHUNKS_TO_RETRIEVE", "6"))
