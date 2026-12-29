"""
backend/api/routes/documents.py — Document management endpoints

GET  /api/documents           → list all documents for default_user
POST /api/documents/upload    → upload + ingest a file
DELETE /api/documents/{id}    → delete document record (registry only)

All routes use USER_ID = "default_user" matching frontend/app.py convention.
No auth layer yet — same decision as the Streamlit UI.

Pydantic response models defined here so the React frontend has a stable
contract. Field names match DocumentRecord ORM fields exactly (verified
against backend/memory/models.py).
"""

from __future__ import annotations

import time
from typing import List, Optional
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.core.logging import logger
from backend.core.config import settings
from backend.memory.db import init_db
from backend.memory.documents import DocumentRegistry
from backend.startup_ingest import run_startup_ingest
from backend.vectorstore.ingest import ingest_file
from backend.vectorstore.chroma import get_vector_store

router = APIRouter(tags=["documents"])

USER_ID = "default_user"

# ── Response models ───────────────────────────────────────────────────────────

class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    file_size_kb: int
    page_count: Optional[int]
    status: str
    uploaded_at: str   # ISO string — datetime not JSON-serialisable by default

class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int
    file_size_kb: int
    status: str
    message: str

class DeleteResponse(BaseModel):
    deleted: bool
    document_id: str
    message: str

# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_registry() -> DocumentRegistry:
    init_db()
    return DocumentRegistry()

def _record_to_response(record) -> DocumentResponse:
    return DocumentResponse(
        document_id= record.document_id,
        filename=    record.filename,
        file_type=   record.file_type,
        file_size_kb=round(record.file_size_kb),
        page_count=  record.page_count,
        status=      record.status,
        uploaded_at= record.uploaded_at.isoformat() if record.uploaded_at else "",
    )

# ── Routes ────────────────────────────────────────────────────────────────────

@router.get("/documents", response_model=List[DocumentResponse])
async def list_documents():
    """
    Return all documents for the current user, newest first.
    Called by the React sidebar on mount and after every upload/delete.
    """
    await run_in_threadpool(run_startup_ingest)
    registry = _get_registry()
    records  = registry.list_documents(USER_ID)
    return [_record_to_response(r) for r in records]


@router.post("/documents/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Accept a PDF or DOCX file, run the full ingestion pipeline, and return
    a summary. The frontend shows per-stage processing feedback optimistically
    (Parsing → Chunking → Embedding → Ready) while this endpoint runs.

    existing_hashes=set() — same decision as Streamlit UI: duplicate detection
    bypassed at the API layer because DocumentRegistry has no get-all-hashes
    endpoint. Full dedup can be added later.
    """
    # Validate file type before reading bytes
    filename  = file.filename or "upload"
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in ("pdf", "docx"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '.{extension}'. Only PDF and DOCX are supported.",
        )

    # Validate file size before ingestion
    file_bytes = await file.read()
    size_mb    = len(file_bytes) / (1024 * 1024)
    if size_mb > settings.max_file_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Maximum is {settings.max_file_size_mb} MB.",
        )

    logger.info(f"API upload: {filename} ({size_mb:.1f} MB)")

    try:
        result = ingest_file(
            file_bytes=      file_bytes,
            filename=        filename,
            existing_hashes= set(),
            user_id=         USER_ID,
        )
        return UploadResponse(
            document_id= result["document_id"],
            filename=    filename,
            chunks=      result["chunks"],
            file_size_kb=round(result["file_size_kb"]),
            status=      "ready",
            message=     f"Successfully indexed {result['chunks']} chunks.",
        )
    except ValueError as e:
        # ingest_file raises ValueError for user-facing errors (duplicate, too little text, etc.)
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.error(f"Ingestion failed for {filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")


@router.delete("/documents/{document_id}", response_model=DeleteResponse)
async def delete_document(document_id: str):
    """
    Remove a document from the registry (SQLite) and ChromaDB chunks.
    This is a full delete — registry record + all chunks in the vector store.
    (The Streamlit UI only deleted the registry record; the API does both
    since the React UI shows a clean delete experience.)
    """
    registry = _get_registry()

    # Verify the document exists and belongs to this user
    record = registry.get_document(document_id, USER_ID)
    if not record:
        raise HTTPException(
            status_code=404,
            detail=f"Document '{document_id}' not found.",
        )

    # Delete from ChromaDB first (chunks), then registry (metadata)
    try:
        store = get_vector_store()
        store.delete_document(document_id, USER_ID)
        logger.info(f"API: deleted ChromaDB chunks for document {document_id}")
    except Exception as e:
        logger.warning(f"ChromaDB delete failed for {document_id}: {e} — continuing to registry delete")

    deleted = registry.delete_document_record(document_id, USER_ID)
    return DeleteResponse(
        deleted=     deleted,
        document_id= document_id,
        message=     "Document deleted." if deleted else "Document not found in registry.",
    )
