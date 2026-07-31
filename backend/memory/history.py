"""
ConversationHistory — save and retrieve conversation turns.

Used by RAGPipeline (Section 5/6 integration) to:
1. Fetch the last N turns for a session before generating an answer
   (so the LLM prompt can include recent context).
2. Save the new turn after generation completes.

N (how many past turns to include) is configurable via
settings.CONVERSATION_HISTORY_TURNS, default 3.
"""

from __future__ import annotations
from typing import List

from backend.core.config import settings
from backend.core.logging import logger
from backend.memory.db import get_session, init_db
from backend.memory.models import ConversationTurn
from backend.memory.sessions import ChatSessionRegistry
from backend.llm.response import RAGResponse


class ConversationHistory:
    """
    Wraps SQLAlchemy session management for conversation turn storage.
    Call init_db() once at app startup (e.g. in RAGPipeline.__init__)
    before using this class.
    """

    def get_recent_turns(
        self,
        session_id: str,
        limit: int | None = None,
    ) -> List[ConversationTurn]:
        """
        Fetch the most recent `limit` turns for a session, oldest first
        (so they read naturally when formatted into a prompt).

        Args:
            session_id: The conversation session to fetch turns for.
            limit:      Max turns to return. Defaults to
                        settings.CONVERSATION_HISTORY_TURNS.

        Returns:
            List of ConversationTurn, oldest-first, length <= limit.
        """
        n = limit if limit is not None else settings.CONVERSATION_HISTORY_TURNS

        db = get_session()
        try:
            turns = (
                db.query(ConversationTurn)
                .filter(ConversationTurn.session_id == session_id)
                .order_by(ConversationTurn.created_at.desc())
                .limit(n)
                .all()
            )
            turns.reverse()  # oldest first
            return turns
        finally:
            db.close()

    def save_turn(
        self,
        session_id: str,
        user_id: str,
        query: str,
        response: RAGResponse,
    ) -> ConversationTurn:
        """
        Persist a completed Q&A turn.

        Args:
            session_id: Conversation this turn belongs to.
            user_id:    The user who asked the question.
            query:      The user's question text.
            response:   The RAGResponse returned by RAGPipeline.generate_answer().

        Returns:
            The saved ConversationTurn (with id and created_at populated).
        """
        db = get_session()
        try:
            turn = ConversationTurn(
                session_id=session_id,
                user_id=user_id,
                query=query,
                answer=response.answer,
                citations=[c.as_dict() for c in response.citations],
                is_thin_context=int(response.is_thin_context),
                is_no_context=int(response.is_no_context),
                is_error=int(response.is_error),
            )
            db.add(turn)
            db.commit()
            db.refresh(turn)
            logger.debug(f"Saved conversation turn: session={session_id}, id={turn.id}")
        finally:
            db.close()

        # Separate table, separate transaction — tracks this session for
        # "Recent Chats" / starring / sharing. Wrapped so a failure here
        # can't take down the turn save above, which already succeeded.
        try:
            ChatSessionRegistry().upsert_on_turn(
                session_id=session_id, user_id=user_id, query=query
            )
        except Exception as e:
            logger.warning(f"Failed to update chat session record for {session_id}: {e}")

        return turn

    def get_all_turns(self, session_id: str) -> List[ConversationTurn]:
        """
        Fetch the FULL turn history for a session, oldest first, with no
        limit — used when reloading a past chat into the UI ("Recent
        Chats") or rendering a public share page. Unlike
        get_recent_turns(), which is deliberately capped at
        settings.CONVERSATION_HISTORY_TURNS for prompt-building only.
        """
        db = get_session()
        try:
            return (
                db.query(ConversationTurn)
                .filter(ConversationTurn.session_id == session_id)
                .order_by(ConversationTurn.created_at.asc())
                .all()
            )
        finally:
            db.close()

    def clear_session(self, session_id: str) -> int:
        """
        Delete all turns for a session (e.g. user clicks "clear chat").

        Returns:
            Number of turns deleted.
        """
        db = get_session()
        try:
            count = (
                db.query(ConversationTurn)
                .filter(ConversationTurn.session_id == session_id)
                .delete()
            )
            db.commit()
            logger.info(f"Cleared {count} turns for session={session_id}")
            return count
        finally:
            db.close()
