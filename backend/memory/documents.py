"""
DocumentRegistry — track uploaded documents per user (Section 6.3 workspaces).

This is a "workspace" in the simplest sense that fits the current system:
since there's no auth/session concept yet, a workspace IS the set of
documents belonging to one user_id. No separate Workspace table — list
by user_id is the core operation.

This table MIRRORS ChromaDB's chunk-level metadata; it does not replace it.
ChromaDB remains the source of truth for chunks/embeddings. This table is
the fast path for "what documents does this user have" without aggregating
across potentially thousands of chunks.
"""

from __future__ import annotations
from typing import List, Optional

from backend.core.logging import logger
from backend.memory.db import get_session
from backend.memory.models import DocumentRecord


class DocumentRegistry:
    """
    Wraps SQLAlchemy session management for document record tracking.
    Call init_db() (from backend.memory.db) once at app startup before
    using this class — same requirement as ConversationHistory.
    """

    def register_document(
        self,
        document_id: str,
        user_id: str,
        filename: str,
        file_type: str,
        file_size_kb: int,
        page_count: Optional[int] = None,
        status: str = "ready",
        error_message: Optional[str] = None,
    ) -> DocumentRecord:
        """
        Save a new document record, typically called right after a
        successful ingest_file() call in backend/vectorstore/ingest.py.

        Args:
            document_id:   Must match the document_id used in ChromaDB's
                           chunk metadata for this upload.
            user_id:       Owner of this document.
            filename:      Original filename as uploaded.
            file_type:     FileType enum value as a string (e.g. "pdf").
            file_size_kb:  File size in kilobytes.
            page_count:    Number of pages, if applicable (None for txt/md).
            status:        DocumentStatus enum value as a string. Defaults
                           to "ready" since this is typically called after
                           successful ingestion.
            error_message: Set if status is "failed".

        Returns:
            The saved DocumentRecord.
        """
        db = get_session()
        try:
            record = DocumentRecord(
                document_id=document_id,
                user_id=user_id,
                filename=filename,
                file_type=file_type,
                file_size_kb=file_size_kb,
                page_count=page_count,
                status=status,
                error_message=error_message,
            )
            db.merge(record)  # merge, not add: safe to re-register on re-upload/retry
            db.commit()
            logger.info(f"Registered document: id={document_id}, filename={filename!r}, "
                        f"user={user_id}")
            return record
        finally:
            db.close()

    def list_documents(self, user_id: str) -> List[DocumentRecord]:
        """
        List all documents for a user (their "workspace"), newest first.

        Args:
            user_id: The user whose documents to list.

        Returns:
            List of DocumentRecord, most recently uploaded first.
        """
        db = get_session()
        try:
            records = (
                db.query(DocumentRecord)
                .filter(DocumentRecord.user_id == user_id)
                .order_by(DocumentRecord.uploaded_at.desc())
                .all()
            )
            return records
        finally:
            db.close()

    def get_document(self, document_id: str, user_id: str) -> Optional[DocumentRecord]:
        """
        Fetch a single document record, scoped to the owning user_id so
        one user can't query another user's document by guessing an ID.

        Returns:
            The DocumentRecord, or None if not found / not owned by user_id.
        """
        db = get_session()
        try:
            record = (
                db.query(DocumentRecord)
                .filter(
                    DocumentRecord.document_id == document_id,
                    DocumentRecord.user_id == user_id,
                )
                .first()
            )
            return record
        finally:
            db.close()

    def delete_document_record(self, document_id: str, user_id: str) -> bool:
        """
        Remove a document's record from the registry. Does NOT delete the
        underlying chunks from ChromaDB — callers that want a full delete
        should also call ChromaVectorStore.delete_document() separately.
        (Full delete-everywhere is out of scope for 6.3 per the agreed
        scope; this exists as a small building block for that future work.)

        Returns:
            True if a record was deleted, False if none was found.
        """
        db = get_session()
        try:
            deleted = (
                db.query(DocumentRecord)
                .filter(
                    DocumentRecord.document_id == document_id,
                    DocumentRecord.user_id == user_id,
                )
                .delete()
            )
            db.commit()
            return deleted > 0
        finally:
            db.close()
