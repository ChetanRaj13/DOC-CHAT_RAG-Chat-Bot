"""
backend/api/routes/chat.py — Chat endpoint

POST /api/chat   → run RAGPipeline.generate_answer(), return RAGResponse

The RAGPipeline is instantiated once at module load and reused across all
requests — same singleton pattern used in the Streamlit UI. This avoids
reloading the cross-encoder model (~500MB) on every request.

Session management: session_id is passed in from the React frontend.
The frontend generates a UUID on mount and keeps it in React state for
the lifetime of the browser tab — matching the Streamlit session_id pattern.
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel
from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool

from backend.core.logging import logger
from backend.llm.pipeline import RAGPipeline
from backend.startup_ingest import run_startup_ingest

router = APIRouter(tags=["chat"])

USER_ID = "default_user"

# ── Lazy singleton ────────────────────────────────────────────────────────────
# RAGPipeline loads the cross-encoder model on first instantiation (~9s on CPU).
# We defer this until the first /api/chat request so the server starts instantly
# and the React UI loads without waiting for model initialisation.
_pipeline: RAGPipeline | None = None

def _get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        logger.info("Initialising RAGPipeline on first chat request...")
        _pipeline = RAGPipeline()
        logger.info("RAGPipeline ready")
    return _pipeline

# ── Request / response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query:        str
    session_id:   str
    document_ids: Optional[List[str]] = None   # None = search all documents

class CitationResponse(BaseModel):
    index:           int
    filename:        str
    file_type:       str
    page_number:     int
    chunk_index:     int
    total_chunks:    int
    relevance_score: float
    label:           str

class ChatResponse(BaseModel):
    answer:          str
    citations:       List[CitationResponse]
    is_thin_context: bool
    is_no_context:   bool
    is_error:        bool
    session_id:      str

# ── Route ─────────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Run the full RAG pipeline for a user query.

    The pipeline:
      fetch history → dense search → BM25 → RRF → rerank → Groq → save turn

    Returns a structured response the React frontend renders directly.
    Never raises — errors are represented via is_error=True in the response
    body (same contract as RAGPipeline.generate_answer()).
    """
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    logger.info(
        f"API chat: query='{query[:60]}...', "
        f"session={request.session_id[:8]}..., "
        f"document_ids={request.document_ids}"
    )

    await run_in_threadpool(run_startup_ingest)
    pipeline = _get_pipeline()

    # generate_answer() never raises — errors come back as is_error=True
    response = pipeline.generate_answer(
        query=        query,
        user_id=      USER_ID,
        session_id=   request.session_id,
        document_ids= request.document_ids,
    )

    # Convert Citation objects → CitationResponse dicts
    citations = [
        CitationResponse(
            index=           c.index,
            filename=        c.filename,
            file_type=       c.file_type,
            page_number=     c.page_number,
            chunk_index=     c.chunk_index,
            total_chunks=    c.total_chunks,
            relevance_score= round(c.relevance_score, 4),
            label=           c.as_label(),
        )
        for c in response.citations
    ]

    return ChatResponse(
        answer=          response.answer,
        citations=       citations,
        is_thin_context= response.is_thin_context,
        is_no_context=   response.is_no_context,
        is_error=        response.is_error,
        session_id=      request.session_id,
    )
