# backend/vectorstore/ingest.py
#
# Section 6.3 addition: after successful chunk storage, also register the
# document in the SQLite DocumentRegistry (backend/memory/documents.py) so
# it shows up in the user's workspace document list. This mirrors what's
# already in ChromaDB's metadata; it doesn't replace it.

from backend.ingestion.pipeline import process_document
from backend.embeddings.sentence_transformer import get_embedder
from backend.vectorstore.chroma import get_vector_store
from backend.core.logging import logger
from backend.memory.db import init_db
from backend.memory.documents import DocumentRegistry

_document_registry = DocumentRegistry()


def ingest_file(
    file_bytes:      bytes,
    filename:        str,
    existing_hashes: set[str],
    user_id:         str,
) -> dict:
    """
    Full end-to-end ingestion:
    parse -> clean -> chunk -> embed -> store -> register in workspace

    Returns summary dict.
    Raises ValueError on any failure.
    """
    init_db()  # idempotent — ensures the documents/conversation_turns tables exist

    # 1. Parse + chunk
    doc_metadata, chunks, user_id = process_document(
        file_bytes=      file_bytes,
        filename=        filename,
        existing_hashes= existing_hashes,
        user_id=         user_id,
    )

    # 2. Embed all chunks
    embedder = get_embedder()
    texts      = [c.text for c in chunks]
    logger.info(f"Embedding {len(texts)} chunks...")
    embeddings = embedder.embed_texts(texts)

    # 3. Attach user_id to each chunk's metadata before storing
    store = get_vector_store()
    # Patch user_id into serialization via a quick monkey-patch approach
    # (cleaner solution: add user_id to ChunkMetadata in Section 4)
    for chunk in chunks:
        chunk.metadata.__dict__["user_id"] = user_id

    # 4. Store in vector DB
    store.add_chunks(chunks, embeddings)

    # 5. Register document in the user's workspace (Section 6.3)
    # file_size_kb is normalised to an int here — process_document() returns
    # it as a raw byte-count division (e.g. 68.294921875), and every
    # consumer downstream (DocumentRecord, DocumentResponse, UploadResponse)
    # declares file_size_kb as an int. Rounding once here, before either
    # consumer touches it, keeps the unit clean everywhere from this point on.
    file_size_kb = round(doc_metadata.file_size_kb)

    try:
        _document_registry.register_document(
            document_id=doc_metadata.document_id,
            user_id=user_id,
            filename=filename,
            file_type=doc_metadata.file_type.value if hasattr(doc_metadata.file_type, "value")
                       else str(doc_metadata.file_type),
            file_size_kb=file_size_kb,
            page_count=getattr(doc_metadata, "page_count", None),
            status="ready",
        )
    except Exception as e:
        # Don't fail the whole upload if workspace registration has an issue —
        # the chunks are already safely stored in ChromaDB. Log and move on;
        # this can be backfilled later if needed.
        logger.error(f"Failed to register document in workspace registry: {e}")

    return {
        "document_id":  doc_metadata.document_id,
        "filename":     filename,
        "chunks":       len(chunks),
        "file_size_kb": file_size_kb,
        "status":       "ready",
    }
