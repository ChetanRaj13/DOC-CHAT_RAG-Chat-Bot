"""
SQLAlchemy ORM models for conversation history and document tracking.

ConversationTurn: one row per Q&A exchange (Section 6.1).
DocumentRecord: one row per uploaded document, mirroring (not replacing)
ChromaDB's chunk-level metadata — this table answers "what documents does
this user have" quickly, without aggregating across potentially thousands
of chunks in ChromaDB (Section 6.3).

Citations/metadata fields use JSON where SQLite has no native array type —
SQLAlchemy's JSON column handles serialization automatically.
"""

from __future__ import annotations
from datetime import datetime

from sqlalchemy import Column, String, Text, DateTime, JSON, Integer
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class ConversationTurn(Base):
    """A single Q&A exchange within a conversation session."""

    __tablename__ = "conversation_turns"

    id = Column(Integer, primary_key=True, autoincrement=True)
    session_id = Column(String, nullable=False, index=True)
    user_id = Column(String, nullable=False, index=True)
    query = Column(Text, nullable=False)
    answer = Column(Text, nullable=False)
    citations = Column(JSON, nullable=False, default=list)  # list[dict], from Citation.as_dict()
    is_thin_context = Column(Integer, nullable=False, default=0)  # SQLite has no bool; 0/1
    is_no_context = Column(Integer, nullable=False, default=0)
    is_error = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<ConversationTurn session={self.session_id} query={self.query[:40]!r}>"


class DocumentRecord(Base):
    """
    Tracks an uploaded document's metadata for a user (their "workspace").

    document_id matches the document_id used in ChromaDB's chunk metadata
    (ChunkMetadata.document_id) — this table doesn't duplicate chunk content,
    only the document-level summary needed to list/browse a user's uploads.

    Mirrors backend.models.schemas.DocumentMetadata, plus user_id (which
    DocumentMetadata doesn't carry — same gap pattern seen with ChunkMetadata
    in earlier sections, addressed here upfront).
    """

    __tablename__ = "documents"

    document_id = Column(String, primary_key=True)  # UUID, matches ChromaDB's document_id
    user_id = Column(String, nullable=False, index=True)
    filename = Column(String, nullable=False)
    file_type = Column(String, nullable=False)  # FileType enum value, stored as string
    file_size_kb = Column(Integer, nullable=False)
    page_count = Column(Integer, nullable=True)  # None for non-paginated formats (txt, md)
    status = Column(String, nullable=False, default="pending")  # DocumentStatus enum value
    error_message = Column(Text, nullable=True)
    uploaded_at = Column(DateTime, nullable=False, default=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<DocumentRecord id={self.document_id} filename={self.filename!r} status={self.status}>"


class ChatSession(Base):
    """
    One row per distinct chat session (one per "New Chat" click that
    actually gets used) — separate from ConversationTurn because starring,
    a display title, and a public share link are all properties of the
    whole conversation, not of any single Q&A exchange within it.

    Created lazily: the first time a turn is saved for a session_id
    (see ChatSessionRegistry.upsert_on_turn(), called from
    ConversationHistory.save_turn()) — not when the session_id is merely
    generated client-side on "New Chat" — so a session a user starts but
    never sends a message in doesn't show up as an empty "Recent Chat".
    """

    __tablename__ = "chat_sessions"

    session_id = Column(String, primary_key=True)
    user_id = Column(String, nullable=False, index=True)
    title = Column(String, nullable=False)  # derived from the first query, truncated
    is_starred = Column(Integer, nullable=False, default=0)  # SQLite has no bool; 0/1
    share_token = Column(String, nullable=True, unique=True, index=True)  # None = not shared
    created_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    updated_at = Column(DateTime, nullable=False, default=datetime.utcnow, onupdate=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<ChatSession id={self.session_id} title={self.title!r} starred={bool(self.is_starred)}>"

# ── ADD THIS TO backend/memory/models.py ──────────────────────────────────
#
# Paste this class into your existing models.py (same file that already
# has ConversationTurn, DocumentRecord, and ChatSession). It uses the same
# Base, same Column/JSON/DateTime imports already present there — no new
# imports needed beyond what's already in that file.

class ResumeProfile(Base):
    """
    One row per uploaded resume. Separate table from DocumentRecord —
    resumes have structured fields (name, email, skills, etc.) that plain
    documents don't, and are queried very differently (matched against a
    job description, not chatted with directly).

    `embedding` stores the resume's vector as a JSON list of floats.
    Storing it here (rather than in a proper vector DB) keeps this
    feature self-contained and dependency-free from the existing
    ChromaDB wrapper — see backend/resume/matcher.py for how it's used.
    Fine at resume-dataset scale (hundreds–low thousands of rows); if
    the dataset grows much larger, this is the one piece that would
    move into a real vector index.
    """

    __tablename__ = "resume_profiles"

    resume_id   = Column(String, primary_key=True)   # UUID
    user_id     = Column(String, nullable=False, index=True)
    filename    = Column(String, nullable=False)

    # Extracted structured fields
    name        = Column(String, nullable=True)
    email       = Column(String, nullable=True)
    phone       = Column(String, nullable=True)
    location    = Column(String, nullable=True)
    linkedin    = Column(String, nullable=True)
    education   = Column(JSON, nullable=False, default=list)   # list[dict]
    experience  = Column(JSON, nullable=False, default=list)   # list[dict]
    skills      = Column(JSON, nullable=False, default=list)   # list[str]

    raw_text    = Column(Text, nullable=False)        # full parsed resume text, used for matching
    embedding   = Column(JSON, nullable=False)         # list[float] — vector of raw_text

    status         = Column(String, nullable=False, default="ready")  # "ready" | "failed"
    error_message  = Column(Text, nullable=True)
    uploaded_at    = Column(DateTime, nullable=False, default=datetime.utcnow)

    def __repr__(self) -> str:
        return f"<ResumeProfile id={self.resume_id} name={self.name!r} status={self.status}>"
