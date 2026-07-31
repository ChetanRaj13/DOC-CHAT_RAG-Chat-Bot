"""
backend/memory/sessions.py — ChatSessionRegistry

Tracks chat sessions (one per "New Chat") separately from individual
turns (ConversationTurn, in history.py) — sessions need their own
identity for listing ("Recent Chats"), starring, and public sharing,
none of which fit cleanly on the flat per-turn conversation_turns table.

A ChatSession row is created lazily, the first time a turn is saved for
that session_id (called from ConversationHistory.save_turn() via
upsert_on_turn()) — not when the session_id is merely generated
client-side on "New Chat" — so a chat a user starts but never sends a
message in doesn't show up as an empty entry in "Recent Chats".

Same registry pattern as DocumentRegistry (backend/memory/documents.py):
each method opens its own short-lived SQLAlchemy session via get_session()
and closes it in a finally block.
"""

from __future__ import annotations
import secrets
from datetime import datetime
from typing import List, Optional

from backend.core.logging import logger
from backend.memory.db import get_session
from backend.memory.models import ChatSession

TITLE_MAX_LEN = 60


def _make_title(query: str) -> str:
    """Derive a short session title from the first query asked in it."""
    query = query.strip().replace("\n", " ")
    if len(query) <= TITLE_MAX_LEN:
        return query
    return query[:TITLE_MAX_LEN].rstrip() + "…"


class ChatSessionRegistry:
    """Wraps SQLAlchemy session management for ChatSession rows."""

    def upsert_on_turn(self, session_id: str, user_id: str, query: str) -> None:
        """
        Called by ConversationHistory.save_turn() after every turn.
        Creates the ChatSession row on the first turn (title = that
        query, truncated); on later turns just bumps updated_at so the
        session sorts to the top of "Recent Chats" by recency.
        """
        db = get_session()
        try:
            existing = (
                db.query(ChatSession)
                .filter(ChatSession.session_id == session_id)
                .first()
            )
            if existing is None:
                db.add(ChatSession(
                    session_id=session_id,
                    user_id=user_id,
                    title=_make_title(query),
                ))
                logger.debug(f"Created chat session record: {session_id}")
            else:
                existing.updated_at = datetime.utcnow()
            db.commit()
        finally:
            db.close()

    def list_sessions(self, user_id: str, starred_only: bool = False) -> List[ChatSession]:
        """All sessions for a user, most recently active first."""
        db = get_session()
        try:
            q = db.query(ChatSession).filter(ChatSession.user_id == user_id)
            if starred_only:
                q = q.filter(ChatSession.is_starred == 1)
            return q.order_by(ChatSession.updated_at.desc()).all()
        finally:
            db.close()

    def get_session_record(self, session_id: str, user_id: str) -> Optional[ChatSession]:
        db = get_session()
        try:
            return (
                db.query(ChatSession)
                .filter(ChatSession.session_id == session_id, ChatSession.user_id == user_id)
                .first()
            )
        finally:
            db.close()

    def set_starred(self, session_id: str, user_id: str, starred: bool) -> Optional[ChatSession]:
        """Returns the updated ChatSession, or None if no matching session exists."""
        db = get_session()
        try:
            record = (
                db.query(ChatSession)
                .filter(ChatSession.session_id == session_id, ChatSession.user_id == user_id)
                .first()
            )
            if record is None:
                return None
            record.is_starred = int(starred)
            db.commit()
            db.refresh(record)
            return record
        finally:
            db.close()

    def create_share_link(self, session_id: str, user_id: str) -> Optional[str]:
        """
        Generate (or return the existing) share token for a session.
        Idempotent on purpose: re-clicking "Share" shouldn't invalidate a
        link someone else was already given. Returns None if the session
        doesn't exist or isn't this user's.
        """
        db = get_session()
        try:
            record = (
                db.query(ChatSession)
                .filter(ChatSession.session_id == session_id, ChatSession.user_id == user_id)
                .first()
            )
            if record is None:
                return None
            if not record.share_token:
                record.share_token = secrets.token_urlsafe(16)
                db.commit()
                db.refresh(record)
                logger.info(f"Created share link for session {session_id}")
            return record.share_token
        finally:
            db.close()

    def revoke_share_link(self, session_id: str, user_id: str) -> bool:
        """Remove a session's share token, so the old link stops working."""
        db = get_session()
        try:
            record = (
                db.query(ChatSession)
                .filter(ChatSession.session_id == session_id, ChatSession.user_id == user_id)
                .first()
            )
            if record is None or not record.share_token:
                return False
            record.share_token = None
            db.commit()
            logger.info(f"Revoked share link for session {session_id}")
            return True
        finally:
            db.close()

    def get_by_share_token(self, share_token: str) -> Optional[ChatSession]:
        """
        Look up a session by its public share token — deliberately NOT
        filtered by user_id. Anyone holding the link is meant to be able
        to view it, regardless of which "user" they are.
        """
        db = get_session()
        try:
            return (
                db.query(ChatSession)
                .filter(ChatSession.share_token == share_token)
                .first()
            )
        finally:
            db.close()

    def rename_session(self, session_id: str, user_id: str, new_title: str) -> Optional[ChatSession]:
        """Returns the updated ChatSession, or None if no matching session exists."""
        db = get_session()
        try:
            record = (
                db.query(ChatSession)
                .filter(ChatSession.session_id == session_id, ChatSession.user_id == user_id)
                .first()
            )
            if record is None:
                return None
            new_title = new_title.strip()
            if new_title:  # ignore empty renames rather than saving a blank title
                record.title = new_title[:TITLE_MAX_LEN]
                db.commit()
                db.refresh(record)
            return record
        finally:
            db.close()

    def delete_session(self, session_id: str, user_id: str) -> bool:
        """
        Delete a ChatSession row. Does NOT delete its ConversationTurn rows —
        that's a separate table, cleaned up via ConversationHistory.clear_session()
        (already exists in history.py). The API route calls both.
        """
        db = get_session()
        try:
            count = (
                db.query(ChatSession)
                .filter(ChatSession.session_id == session_id, ChatSession.user_id == user_id)
                .delete()
            )
            db.commit()
            return count > 0
        finally:
            db.close()