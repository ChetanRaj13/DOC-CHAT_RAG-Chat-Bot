"""
SQLAlchemy engine and session factory for conversation memory.

This is the first SQLAlchemy engine in the codebase (Sections 1-5 used
ChromaDB metadata for everything, no separate SQL table existed yet).

check_same_thread=False is required for SQLite when accessed from multiple
threads, which will happen once FastAPI (Section 7) serves concurrent
requests. SQLite still serializes writes internally, so this is safe for
a single-file, low-concurrency RAG app — not a production multi-writer
setup, but correct for this project's scale.
"""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from backend.core.config import settings
from backend.core.logging import logger
from backend.memory.models import Base

# settings.sqlite_path is a Path, e.g. ./data/sqlite/rag.db
_engine = create_engine(
    f"sqlite:///{settings.sqlite_path}",
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False)


def init_db() -> None:
    """
    Create all tables if they don't exist yet.
    Safe to call multiple times — Base.metadata.create_all() is idempotent.
    """
    Base.metadata.create_all(bind=_engine)
    logger.info(f"Conversation memory DB ready at {settings.sqlite_path}")


def get_session() -> Session:
    """
    Return a new SQLAlchemy session. Caller is responsible for closing it
    (use as a context manager or call .close() explicitly).
    """
    return SessionLocal()
