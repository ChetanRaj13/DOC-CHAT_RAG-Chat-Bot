# tests/test_multidoc.py  (Section 8.3: added pytest markers)
# Logic unchanged from Section 6.2 — only markers added.

import uuid
import pytest
from datetime import datetime

from backend.embeddings.sentence_transformer import get_embedder
from backend.vectorstore.chroma import get_vector_store
from backend.models.schemas import TextChunk, ChunkMetadata, FileType
from backend.retrieval.retriever import Retriever
from backend.llm.pipeline import RAGPipeline

TEST_USER = "test_multidoc_user"


def make_chunk(text, filename, doc_id):
    return TextChunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=str(uuid.uuid4()),
            document_id=doc_id,
            filename=filename,
            file_type=FileType.PDF,
            page_number=1,
            chunk_index=0,
            total_chunks=1,
            char_start=0,
            char_end=len(text),
            uploaded_at=datetime.utcnow(),
            user_id=TEST_USER,
        ),
    )


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


@pytest.fixture(scope="module")
def pipeline():
    return RAGPipeline()


@pytest.fixture(scope="module", autouse=True)
def ingest_two_documents():
    embedder = get_embedder()
    store = get_vector_store()
    doc_a_id = str(uuid.uuid4())
    doc_b_id = str(uuid.uuid4())
    chunk_a = make_chunk(
        "The Rajasthan Platform-Based Gig Workers Act 2023 requires "
        "aggregators to contribute 1-2% of transaction value to a welfare fund.",
        "gig_workers_act.pdf", doc_a_id,
    )
    chunk_b = make_chunk(
        "MGNREGA guarantees 100 days of wage employment per financial year "
        "to rural households, with payment due within 15 days of work completion.",
        "mgnrega_report.pdf", doc_b_id,
    )
    embeddings = embedder.embed_texts([chunk_a.text, chunk_b.text])
    store.add_chunks([chunk_a, chunk_b], embeddings)
    yield {"doc_a": doc_a_id, "doc_b": doc_b_id}
    store.delete_document(doc_a_id, TEST_USER)
    store.delete_document(doc_b_id, TEST_USER)


@pytest.mark.multidoc
@pytest.mark.slow
def test_no_filter_searches_all_documents(retriever, ingest_two_documents):
    chunks, _ = retriever.retrieve(
        query="welfare fund contribution and wage employment rules",
        user_id=TEST_USER,
    )
    doc_ids_found = {c.metadata.get("document_id") for c in chunks}
    assert len(doc_ids_found) >= 1
    print(f"\n✅ Unscoped search found chunks from {len(doc_ids_found)} document(s)")


@pytest.mark.multidoc
@pytest.mark.slow
def test_filter_scopes_to_one_document(retriever, ingest_two_documents):
    doc_a_id = ingest_two_documents["doc_a"]
    chunks, _ = retriever.retrieve(
        query="welfare fund and wage employment",
        user_id=TEST_USER,
        document_ids=[doc_a_id],
    )
    assert len(chunks) > 0
    for c in chunks:
        assert c.metadata.get("document_id") == doc_a_id
    print(f"\n✅ Scoped search correctly returned only doc_a chunks")


@pytest.mark.multidoc
@pytest.mark.slow
def test_filter_excludes_other_document_even_if_more_relevant(retriever, ingest_two_documents):
    doc_a_id = ingest_two_documents["doc_a"]
    chunks, _ = retriever.retrieve(
        query="100 days of wage employment rural households MGNREGA",
        user_id=TEST_USER,
        document_ids=[doc_a_id],
    )
    for c in chunks:
        assert c.metadata.get("document_id") == doc_a_id
    print(f"\n✅ Filter correctly excluded doc_b")


@pytest.mark.multidoc
@pytest.mark.slow
def test_pipeline_respects_document_scoping(pipeline, ingest_two_documents):
    doc_b_id = ingest_two_documents["doc_b"]
    session_id = f"test-multidoc-session-{uuid.uuid4()}"
    response = pipeline.generate_answer(
        query="What does MGNREGA guarantee?",
        user_id=TEST_USER,
        session_id=session_id,
        document_ids=[doc_b_id],
    )
    assert not response.is_no_context
    assert not response.is_error
    for citation in response.citations:
        assert citation.document_id == doc_b_id
    print(f"\n✅ Pipeline answer scoped correctly")
    pipeline._history.clear_session(session_id)
