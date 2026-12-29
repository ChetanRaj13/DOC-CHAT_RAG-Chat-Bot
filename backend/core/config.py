# backend/core/config.py

import os
from pydantic_settings import BaseSettings
from pydantic import Field
from pathlib import Path

_DATA_ROOT = Path("/tmp/data") if os.getenv("VERCEL") else Path("./data")


class Settings(BaseSettings):

    # --- LLM ---
    llm_provider:   str = Field(default="groq")
    groq_api_key:   str = Field(default="")
    llm_model_name: str = Field(
        default="openai/gpt-oss-120b")

    # --- Embeddings ---
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2")

    # --- Paths ---
    data_dir:        Path = Field(default=_DATA_ROOT)
    upload_dir:      Path = Field(default=_DATA_ROOT / "uploads")
    vectorstore_dir: Path = Field(default=_DATA_ROOT / "vectorstore")
    sqlite_path:     Path = Field(default=_DATA_ROOT / "sqlite" / "rag.db")

    # --- Ingestion ---
    max_file_size_mb: int   = Field(default=50)
    chunk_size:       int   = Field(default=800)
    chunk_overlap:    int   = Field(default=200)

    # Retrieval pipeline
    RETRIEVAL_TOP_K: int = Field(default=20)          # chunks fetched from each source
    RETRIEVAL_RERANK_TOP_N: int = Field(default=5)    # chunks kept after re-ranking
    RETRIEVAL_SCORE_THRESHOLD: float = Field(default=-1000.0)  # cross-encoder minimum score

    # Toggleable cross-encoder re-ranker. Default True (keeps current behaviour).
    # Set ENABLE_RERANKER=false on RAM-constrained deployments (e.g. Render's
    # free tier) — when disabled the ~85MB cross-encoder model is never loaded
    # and retrieval returns the RRF-fused results directly.
    enable_reranker: bool = Field(default=True)

    # --- LLM generation ---
    LLM_TEMPERATURE: float = Field(default=0.1)
    LLM_MAX_TOKENS: int = Field(default=2048)
    LLM_THIN_CONTEXT_MIN_CHUNKS: int = Field(default=2)

    # --- Conversation memory (Section 6.1) ---
    CONVERSATION_HISTORY_TURNS: int = Field(default=3)

    # --- App ---
    app_env:   str = Field(default="development")
    log_level: str = Field(default="INFO")

    user_id: str = Field(default="default_user")

    # --- Telegram ---
    telegram_bot_token: str = Field(default="")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Auto-create directories on startup
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)


# Single shared instance — import this everywhere
settings = Settings()