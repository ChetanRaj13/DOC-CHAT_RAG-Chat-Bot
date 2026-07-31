# tests/conftest.py — shared pytest fixtures and configuration (Section 8.3)
#
# conftest.py is automatically loaded by pytest before any test file runs.
# Fixtures defined here are available to ALL test files without importing.
#
# What lives here vs in individual test files:
#   conftest.py  — fixtures shared across multiple test files (e.g. the
#                  make_chunk helper, which appears in 4 test files verbatim)
#   test_*.py    — fixtures specific to one test file stay in that file
#
# Current contents:
#   1. make_chunk() — shared chunk factory used by retrieval, llm, memory,
#      multidoc tests. Centralising it here means one change fixes all four.
#   2. ensure_db() — session-scoped autouse fixture that calls init_db()
#      once before any test runs. Previously each test file called init_db()
#      inside its own fixture; doing it here is cleaner and idempotent.
#   3. A session-scoped embedder fixture to avoid reloading the 90MB model
#      across test modules when running the full suite.

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path so `import backend.*` works
# when pytest is run from any directory.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uuid
import pytest
from datetime import datetime


# ── DB initialisation (runs once per full test session) ───────────────────────

@pytest.fixture(scope="session", autouse=True)
def ensure_db():
    """
    Call init_db() once before any test in the session runs.
    init_db() is idempotent (creates tables only if they don't exist),
    so calling it here AND inside individual test fixtures is harmless.
    This just guarantees the DB is ready even for test files that don't
    have their own init_db() call.
    """
    from backend.memory.db import init_db
    init_db()


# ── Shared chunk factory ───────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def make_chunk():
    """
    Factory fixture: returns a callable that builds a TextChunk with
    ChunkMetadata. Replaces the identical make_chunk() function copy-pasted
    into test_retrieval.py, test_llm.py, test_memory.py, and test_multidoc.py.

    Usage in a test file:
        def test_something(make_chunk):
            chunk = make_chunk(
                text="...", filename="doc.pdf", doc_id="...",
                user_id="...", page_number=1,
                chunk_index=0, total_chunks=1,
            )
    """
    from backend.models.schemas import TextChunk, ChunkMetadata, FileType

    def _factory(
        text:         str,
        filename:     str,
        doc_id:       str,
        user_id:      str,
        page_number:  int = 1,
        chunk_index:  int = 0,
        total_chunks: int = 1,
        file_type:    "FileType" = None,
    ) -> "TextChunk":
        return TextChunk(
            text=text,
            metadata=ChunkMetadata(
                chunk_id=     str(uuid.uuid4()),
                document_id=  doc_id,
                filename=     filename,
                file_type=    file_type or FileType.PDF,
                page_number=  page_number,
                chunk_index=  chunk_index,
                total_chunks= total_chunks,
                char_start=   0,
                char_end=     len(text),
                uploaded_at=  datetime.utcnow(),
                user_id=      user_id,
            ),
        )
    return _factory


# ── Shared embedder (session-scoped — loads model only once) ──────────────────

@pytest.fixture(scope="session")
def embedder():
    """
    Returns the singleton embedder, loading all-MiniLM-L6-v2 once for the
    entire test session. Without this, each test module that calls
    get_embedder() inside a module-scoped fixture would reload the model
    (because the singleton is process-global but model loading still incurs
    a cold-start cost on first call per process — ~9s as measured in 8.2).

    The embedder singleton (get_embedder()) caches internally too, so this
    fixture and get_embedder() are consistent — both return the same object.
    """
    from backend.embeddings.sentence_transformer import get_embedder
    return get_embedder()


# ── Shared vectorstore (session-scoped) ───────────────────────────────────────

@pytest.fixture(scope="session")
def vectorstore():
    """
    Returns the singleton ChromaDB vectorstore.
    Same rationale as the embedder fixture above.
    """
    from backend.vectorstore.chroma import get_vector_store
    return get_vector_store()
