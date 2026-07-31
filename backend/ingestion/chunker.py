# backend/ingestion/chunker.py

import uuid
from datetime import datetime
from langchain_text_splitters import RecursiveCharacterTextSplitter
from backend.models.schemas import TextChunk, ChunkMetadata, FileType
from backend.ingestion.cleaner import is_meaningful
from backend.core.config import settings
from backend.core.logging import logger


def chunk_document(
    text:        str,
    document_id: str,
    filename:    str,
    file_type:   FileType,
    uploaded_at: datetime,
    page_count:  int | None = None,
) -> list[TextChunk]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],  # priority order
        length_function=len,
    )

    raw_chunks = splitter.split_text(text)

    # Filter out meaningless chunks
    raw_chunks = [c for c in raw_chunks if is_meaningful(c)]

    total = len(raw_chunks)
    chunks = []

    for idx, chunk_text in enumerate(raw_chunks):
        # Estimate page number from position ratio
        estimated_page = None
        if page_count:
            ratio = idx / max(total - 1, 1)
            estimated_page = max(1, round(ratio * page_count))

        # Track character offsets in original text
        char_start = text.find(chunk_text[:50])  # approximate
        char_end   = char_start + len(chunk_text)

        metadata = ChunkMetadata(
            chunk_id=    str(uuid.uuid4()),
            document_id= document_id,
            filename=    filename,
            file_type=   file_type,
            page_number= estimated_page,
            chunk_index= idx,
            total_chunks=total,
            char_start=  max(char_start, 0),
            char_end=    char_end,
            uploaded_at= uploaded_at,
        )

        chunks.append(TextChunk(text=chunk_text, metadata=metadata))

    logger.info(f"Chunked '{filename}' into {total} chunks")
    return chunks