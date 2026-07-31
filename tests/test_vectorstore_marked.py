# tests/test_vectorstore.py  (Section 8.3: added pytest markers)
# Logic unchanged from Section 3 — only markers added.

import pytest
import uuid
from datetime import datetime

from backend.embeddings.sentence_transformer import get_embedder
from backend.vectorstore.chroma import get_vector_store
from backend.models.schemas import TextChunk, ChunkMetadata, FileType


def make_test_chunk(text: str, user_id: str, doc_id: str) -> TextChunk:
    return TextChunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=    str(uuid.uuid4()),
            document_id= doc_id,
            filename=    "test.pdf",
            file_type=   FileType.PDF,
            page_number= 1,
            chunk_index= 0,
            total_chunks=1,
            char_start=  0,
            char_end=    len(text),
            uploaded_at= datetime.utcnow(),
            user_id=     user_id,
        )
    )


@pytest.mark.vectorstore
def test_embed_and_store():
    embedder = get_embedder()
    store    = get_vector_store()

    user_id = "test_user"
    doc_id  = str(uuid.uuid4())
    text    = "The quarterly revenue increased by 23% in Q3 2024."

    chunk      = make_test_chunk(text, user_id, doc_id)
    embeddings = embedder.embed_texts([chunk.text])

    store.add_chunks([chunk], embeddings)
    print("✅ add_chunks passed")

    query_vec = embedder.embed_query("What was the revenue growth?")
    results   = store.search(query_vec, user_id=user_id, top_k=3)

    assert len(results) > 0
    assert results[0].score > 0.5
    print(f"✅ search passed — top score: {results[0].score:.3f}")

    results_other = store.search(query_vec, user_id="other_user", top_k=3)
    for r in results_other:
        assert r.chunk.metadata.document_id != doc_id
    print("✅ user isolation passed")

    store.delete_document(doc_id, user_id)
    assert store.get_chunk_count(user_id, doc_id) == 0
    print("✅ delete_document passed")


if __name__ == "__main__":
    test_embed_and_store()
