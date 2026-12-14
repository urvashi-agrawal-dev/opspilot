"""Runtime settings, read from environment variables or a .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # LLM used by the agent. "offline" is a rule-based stand-in for demos and tests.
    llm_provider: Literal["gemini", "offline"] = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    # How much the model reasons before answering: minimal | low | medium | high.
    # "low" keeps a chat reply to a few seconds; raise it if answers need more reasoning.
    gemini_thinking_level: str = "low"
    llm_timeout_s: float = 45.0

    # Embeddings. "gemini" for production, "sentence-transformers" for a local model,
    # "lsa" for a fully offline TF-IDF + SVD embedder (no downloads, used in CI).
    embedder: Literal["gemini", "sentence-transformers", "lsa"] = "gemini"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    st_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Retrieval
    chunking: Literal["packed", "heading", "fixed"] = "packed"
    chunk_size: int = 800
    chunk_overlap: int = 120
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    top_k: int = 4
    # "Low confidence" thresholds for answering from the knowledge base. min_similarity
    # only applies to vector search; calibrate it per embedder with eval/run_retrieval_eval.py.
    min_similarity: float = 0.0
    min_term_coverage: float = 0.5

    # Vector database. With no url, Qdrant runs embedded. The index is rebuilt on every
    # start, so in-memory is the default; set a folder path only if you need it on disk.
    qdrant_url: str = ""
    qdrant_path: str = ":memory:"
    collection: str = "noorika_kb"

    # Data
    docs_dir: str = str(ROOT / "data" / "docs")
    seed_dir: str = str(ROOT / "data" / "seed")
    database_url: str = f"sqlite:///{ROOT / 'opspilot.db'}"

    # Agent safety limits
    max_agent_steps: int = 6
    tool_timeout_s: float = 8.0
    tool_retries: int = 2


@lru_cache
def get_settings() -> Settings:
    return Settings()