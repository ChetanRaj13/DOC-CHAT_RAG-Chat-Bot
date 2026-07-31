"""
backend/api/routes/sessions.py — Chat session management endpoints

GET    /api/sessions                    → list sessions for default_user
                                           (Recent Chats; ?starred=true for Starred)
GET    /api/sessions/{session_id}       → full transcript for one session
                                           (used to reload a past chat into the UI)
PATCH  /api/sessions/{session_id}/star  → star/unstar a session
POST   /api/sessions/{session_id}/share → create (or return existing) a public share link
DELETE /api/sessions/{session_id}/share → revoke a session's share link
GET    /api/share/{share_token}         → PUBLIC, no USER_ID filtering — fetch a
                                           shared session's transcript by token alone

USER_ID hardcoded to "default_user", matching documents.py and chat.py.
The /share/{share_token} route is the one deliberate exception to that
convention — it's intentionally reachable by anyone with the link.
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel
from fastapi import APIRouter, HTTPException

from backend.core.logging import logger
from backend.memory.db import init_db
from backend.memory.sessions import ChatSessionRegistry
from backend.memory.history import ConversationHistory

router = APIRouter(tags=["sessions"])

USER_ID = "default_user"


def _get_registry() -> ChatSessionRegistry:
    init_db()
    return ChatSessionRegistry()


# ── Response models ───────────────────────────────────────────────────────────

class SessionResponse(BaseModel):
    session_id: str
    title:      str
    is_starred: bool
    is_shared:  bool
    created_at: str
    updated_at: str

class TurnResponse(BaseModel):
    query:           str
    answer:          str
    citations:       List[dict]
    is_thin_context: bool
    is_no_context:   bool
    is_error:        bool
    created_at:      str

class SessionDetailResponse(BaseModel):
    session_id: str
    title:      str
    is_starred: bool
    turns:      List[TurnResponse]

class StarRequest(BaseModel):
    starred: bool

class ShareResponse(BaseModel):
    share_token: str

# ── Helpers ───────────────────────────────────────────────────────────────────

def _session_to_response(record) -> SessionResponse:
    return SessionResponse(
        session_id=record.session_id,
        title=     record.title,
        is_starred=bool(record.is_starred),
        is_shared= bool(record.share_token),
        created_at=record.created_at.isoformat(),
        updated_at=record.updated_at.isoformat(),
    )

def _turn_to_response(turn) -> TurnResponse:
    return TurnResponse(
        query=          turn.query,
        answer=         turn.answer,
        citations=      turn.citations or [],
        is_thin_context=bool(turn.is_thin_context),
        is_no_context=  bool(turn.is_no_context),
        is_error=       bool(turn.is_error),
        created_at=     turn.created_at.isoformat(),
    )

# ── Routes ────────────────────────────────────────────────────────────────────

@router.get("/sessions", response_model=List[SessionResponse])
async def list_sessions(starred: Optional[bool] = None):
    """
    List chat sessions for the current user, most recently active first.
    Pass ?starred=true to get only starred sessions (the "Starred" view) —
    same endpoint backs both the "Recent Chats" and "Starred" sidebar tabs.
    """
    registry = _get_registry()
    records  = registry.list_sessions(USER_ID, starred_only=bool(starred))
    return [_session_to_response(r) for r in records]


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
async def get_session_detail(session_id: str):
    """Full transcript for one session — used to reload a past chat into the UI."""
    registry = _get_registry()
    record   = registry.get_session_record(session_id, USER_ID)
    if not record:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    history = ConversationHistory()
    turns   = history.get_all_turns(session_id)

    return SessionDetailResponse(
        session_id=record.session_id,
        title=     record.title,
        is_starred=bool(record.is_starred),
        turns=     [_turn_to_response(t) for t in turns],
    )


@router.patch("/sessions/{session_id}/star", response_model=SessionResponse)
async def star_session(session_id: str, body: StarRequest):
    """Star or unstar a session."""
    registry = _get_registry()
    record   = registry.set_starred(session_id, USER_ID, body.starred)
    if not record:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return _session_to_response(record)


@router.post("/sessions/{session_id}/share", response_model=ShareResponse)
async def share_session(session_id: str):
    """
    Create (or return the existing) public share token for a session.
    Idempotent — calling this twice doesn't invalidate a previously
    issued link, so re-clicking "Share" is always safe.
    """
    registry = _get_registry()
    token    = registry.create_share_link(session_id, USER_ID)
    if not token:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return ShareResponse(share_token=token)


@router.delete("/sessions/{session_id}/share")
async def revoke_share(session_id: str):
    """Revoke a session's share link — the old URL stops working immediately."""
    registry = _get_registry()
    revoked  = registry.revoke_share_link(session_id, USER_ID)
    return {"revoked": revoked}


# ── Public route — intentionally NOT filtered by USER_ID ─────────────────────
# Anyone holding a share_token can view the transcript it points to, by
# design. This is the one deliberate exception to the USER_ID="default_user"
# convention used everywhere else in this file and in documents.py/chat.py.

@router.get("/share/{share_token}", response_model=SessionDetailResponse)
async def get_shared_session(share_token: str):
    """Public, unauthenticated lookup of a shared session by its token."""
    registry = _get_registry()
    record   = registry.get_by_share_token(share_token)
    if not record:
        raise HTTPException(
            status_code=404,
            detail="This share link is invalid or has been revoked.",
        )

    history = ConversationHistory()
    turns   = history.get_all_turns(record.session_id)

    return SessionDetailResponse(
        session_id=record.session_id,
        title=     record.title,
        is_starred=bool(record.is_starred),
        turns=     [_turn_to_response(t) for t in turns],
    )

class RenameRequest(BaseModel):
    title: str

# 3. Add these two new routes anywhere among the other /sessions/{session_id}
#    routes (e.g. right after star_session):

@router.patch("/sessions/{session_id}", response_model=SessionResponse)
async def rename_session(session_id: str, body: RenameRequest):
    """Rename a chat session's display title."""
    registry = _get_registry()
    record = registry.rename_session(session_id, USER_ID, body.title)
    if not record:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    return _session_to_response(record)


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """
    Fully delete a chat session: the ChatSession row (title, star, share
    link) AND all its ConversationTurn rows (the actual Q&A history) —
    two separate tables, both cleaned up here so nothing orphaned is left
    behind in either.
    """
    registry = _get_registry()
    deleted = registry.delete_session(session_id, USER_ID)

    # Also remove the turn history for this session, regardless of
    # whether the ChatSession row itself existed — defensive cleanup in
    # case the two ever got out of sync.
    history = ConversationHistory()
    turns_deleted = history.clear_session(session_id)

    return {"deleted": deleted, "turns_deleted": turns_deleted}
