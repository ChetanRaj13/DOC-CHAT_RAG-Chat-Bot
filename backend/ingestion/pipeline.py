# backend/ingestion/pipeline.py

import uuid
import hashlib
from datetime import datetime
from pathlib import Path

from backend.core.config import settings
from backend.core.logging import logger
from backend.models.schemas import (
    DocumentMetadata, DocumentStatus, FileType, TextChunk
)
from backend.ingestion.parsers.registry import get_parser
from backend.ingestion.cleaner import clean_text
from backend.ingestion.chunker import chunk_document


def get_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def get_file_type(filename: str) -> FileType:
    ext = Path(filename).suffix.lower().lstrip(".")
    try:
        return FileType(ext)
    except ValueError:
        raise ValueError(f"Unsupported file type: .{ext}")


def validate_file(file_bytes: bytes, filename: str) -> None:
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > settings.max_file_size_mb:
        raise ValueError(
            f"File '{filename}' is {size_mb:.1f}MB — "
            f"maximum allowed is {settings.max_file_size_mb}MB."
        )


def process_document(
    file_bytes:       bytes,
    filename:         str,
    existing_hashes:  set[str],
    user_id:          str,        # pass in from DB to check duplicates
) -> tuple[DocumentMetadata, list[TextChunk]]:
    """
    Full ingestion pipeline.
    Returns (DocumentMetadata, list[TextChunk]) on success.
    Raises ValueError with user-friendly message on any failure.
    """

    # 1. Validate size
    validate_file(file_bytes, filename)

    # 2. Duplicate check
    file_hash = get_file_hash(file_bytes)
    if file_hash in existing_hashes:
        raise ValueError(
            f"'{filename}' has already been uploaded. "
            f"Duplicate files are not allowed."
        )

    # 3. Get parser
    parser = get_parser(filename)

    # 4. Parse
    logger.info(f"Parsing '{filename}'...")
    parsed = parser.parse(file_bytes, filename)

    # 5. Clean
    cleaned_text = clean_text(parsed.text)
    if len(cleaned_text.strip()) < 100:
        raise ValueError(
            f"'{filename}' contains too little extractable text to be useful."
        )

    # 6. Build document metadata
    document_id = str(uuid.uuid4())
    uploaded_at = datetime.utcnow()
    file_type   = get_file_type(filename)

    doc_metadata = DocumentMetadata(
        document_id=  document_id,
        filename=     filename,
        file_type=    file_type,
        file_size_kb= len(file_bytes) / 1024,
        file_hash=    file_hash,
        page_count=   parsed.page_count,
        uploaded_at=  uploaded_at,
        status=       DocumentStatus.PROCESSING,
    )

    # 7. Chunk
    chunks = chunk_document(
        text=        cleaned_text,
        document_id= document_id,
        filename=    filename,
        file_type=   file_type,
        uploaded_at= uploaded_at,
        page_count=  parsed.page_count,
    )

    doc_metadata.status = DocumentStatus.READY
    logger.info(
        f"Pipeline complete: '{filename}' → "
        f"{len(chunks)} chunks, {doc_metadata.file_size_kb:.1f}KB"
    )

    return doc_metadata, chunks, user_id