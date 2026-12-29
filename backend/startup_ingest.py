"""
backend/startup_ingest.py — Auto-ingest fixed documents on cold start.

Called once from main.py's startup event. Checks whether any documents
are already indexed for the bot's user — if not, ingests every file
found in a designated folder. This replaces the manual upload flow
for the Telegram bot deployment, where no human is there to click
the upload button.

Why this approach rather than pre-building the vector store and
committing it to the repo:
  - ChromaDB's SQLite file is binary and large — it would bloat the
    repo and change on every re-ingest.
  - Render's free tier has no persistent disk, so a committed vector
    store file would be wiped on restart anyway.
  - Re-ingesting a fixed document on cold start takes ~3-10 seconds
    (mostly the embedding step) — acceptable for a free-tier setup
    where cold starts already carry a 30-60s wake-up penalty.

SETUP: place your source PDF(s) or DOCX(es) into a folder called
    data/bot_documents/
inside your project root before deploying. That folder is bundled
with your deployment, so Render has access to it at startup.
"""

from __future__ import annotations
import threading
from pathlib import Path

from backend.core.logging import logger
from backend.core.config import settings
from backend.memory.db import init_db
from backend.memory.documents import DocumentRegistry
from backend.vectorstore.ingest import ingest_file

# Folder that contains your fixed, pre-loaded source documents.
# Resolved relative to repo root so it works regardless of cwd.
BOT_DOCUMENTS_DIR = Path(__file__).resolve().parent.parent / "data" / "bot_documents"

# The user_id used throughout the bot — same as in telegram.py
BOT_USER_ID = "default_user"

_ingest_lock = threading.Lock()
_ingest_done = False


def run_startup_ingest() -> None:
    """
    Check if any documents are already indexed. If not, ingest every
    supported file in BOT_DOCUMENTS_DIR. Safe to call on every startup
    or lazily from request handlers — guarded by a lock and idempotent.
    """
    global _ingest_done
    if _ingest_done:
        return

    with _ingest_lock:
        if _ingest_done:
            return

        init_db()
        registry = DocumentRegistry()
        existing = registry.list_documents(BOT_USER_ID)

        if existing:
            logger.info(
                f"Startup ingest: {len(existing)} document(s) already indexed "
                f"({', '.join(d.filename for d in existing)}) — skipping."
            )
            _ingest_done = True
            return

        if not BOT_DOCUMENTS_DIR.exists():
            logger.warning(
                f"Startup ingest: document folder '{BOT_DOCUMENTS_DIR}' not found. "
                f"Create it and add your source PDF/DOCX files before deploying."
            )
            _ingest_done = True
            return

        supported = [".pdf", ".docx"]
        files = [f for f in BOT_DOCUMENTS_DIR.iterdir() if f.suffix.lower() in supported]

        if not files:
            logger.warning(
                f"Startup ingest: no PDF or DOCX files found in '{BOT_DOCUMENTS_DIR}'. "
                f"Add your source documents there and redeploy."
            )
            _ingest_done = True
            return

        logger.info(f"Startup ingest: indexing {len(files)} file(s)...")

        existing_hashes: set[str] = set()
        success_count = 0

        for filepath in sorted(files):
            try:
                file_bytes = filepath.read_bytes()
                result = ingest_file(
                    file_bytes=      file_bytes,
                    filename=        filepath.name,
                    existing_hashes= existing_hashes,
                    user_id=         BOT_USER_ID,
                )
                logger.info(
                    f"Startup ingest: ✓ {filepath.name} "
                    f"— {result['chunks']} chunks indexed"
                )
                success_count += 1
            except Exception as e:
                # Log but continue — one bad file shouldn't block the others
                logger.error(f"Startup ingest: ✗ {filepath.name} failed: {e}")

        logger.info(
            f"Startup ingest complete: {success_count}/{len(files)} file(s) indexed."
        )
        _ingest_done = True
