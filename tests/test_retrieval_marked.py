# tests/test_retrieval.py  (Section 8.3: added pytest markers)
# Logic unchanged from Section 4 — only markers added.

import uuid
import pytest
from datetime import datetime

from backend.embeddings.sentence_transformer import get_embedder
from backend.vectorstore.chroma import get_vector_store
from backend.models.schemas import TextChunk, ChunkMetadata, FileType
from backend.retrieval.retriever import Retriever

TEST_USER = "test_retrieval_user"


def make_chunk(text, filename, doc_id, page_number, chunk_index, total_chunks):
    return TextChunk(
        text=text,
        metadata=ChunkMetadata(
            chunk_id=str(uuid.uuid4()),
            document_id=doc_id,
            filename=filename,
            file_type=FileType.PDF,
            page_number=page_number,
            chunk_index=chunk_index,
            total_chunks=total_chunks,
            char_start=0,
            char_end=len(text),
            uploaded_at=datetime.utcnow(),
            user_id=TEST_USER,
        ),
    )


@pytest.fixture(scope="module")
def retriever():
    return Retriever()


@pytest.fixture(scope="module", autouse=True)
def ingest_sample_chunks():
    embedder = get_embedder()
    store = get_vector_store()
    doc_ids = {
        "gig":     str(uuid.uuid4()),
        "chroma":  str(uuid.uuid4()),
        "mgnrega": str(uuid.uuid4()),
    }
    chunks = [
        make_chunk(
            "The Rajasthan Platform-Based Gig Workers Act 2023 mandates that "
            "aggregators register all gig workers and contribute to a social "
            "security fund. Workers are entitled to grievance redressal within "
            "30 days and cannot be deactivated without prior notice.",
            "gig_workers_act.pdf", doc_ids["gig"], 3, 0, 5,
        ),
        make_chunk(
            "ChromaDB is an open-source vector database designed for AI applications. "
            "It stores embeddings alongside metadata and supports cosine similarity "
            "search. Collections can be persisted to disk for use across sessions.",
            "chromadb_docs.pdf", doc_ids["chroma"], 1, 0, 3,
        ),
        make_chunk(
            "MGNREGA guarantees 100 days of wage employment per financial year to "
            "rural households. The scheme is demand-driven and self-targeting. "
            "Payment must be made within 15 days of work completion.",
            "mgnrega_report.pdf", doc_ids["mgnrega"], 7, 2, 10,
        ),
    ]
    embeddings = embedder.embed_texts([c.text for c in chunks])
    store.add_chunks(chunks, embeddings)
    yield doc_ids
    for doc_id in doc_ids.values():
        store.delete_document(doc_id, TEST_USER)


@pytest.mark.retrieval
def test_retriever_initialises(retriever):
    assert retriever._embedder is not None
    assert retriever._vectorstore is not None
    assert retriever._reranker is not None
    print("\n✅ Retriever initialised")


@pytest.mark.retrieval
@pytest.mark.slow
def test_retrieve_returns_results(retriever):
    chunks, citations = retriever.retrieve(
        query="What are gig worker rights under the Rajasthan Act?",
        user_id=TEST_USER,
    )
    assert len(chunks) > 0
    assert len(citations) == len(chunks)
    print(f"\n✅ retrieve() returned {len(chunks)} chunks")
    print(f"   Top chunk score: {chunks[0].rrf_score:.4f}")


@pytest.mark.retrieval
@pytest.mark.slow
def test_top_result_is_relevant(retriever):
    chunks, _ = retriever.retrieve(
        query="aggregator obligations and gig worker deactivation notice",
        user_id=TEST_USER,
    )
    assert len(chunks) > 0
    top = chunks[0]
    assert "gig" in top.text.lower() or "aggregator" in top.text.lower()
    print(f"\n✅ Top result is correctly the gig-worker chunk")


@pytest.mark.retrieval
@pytest.mark.slow
def test_user_isolation(retriever):
    chunks, _ = retriever.retrieve(
        query="gig workers Rajasthan",
        user_id="completely_different_user_xyz",
    )
    assert len(chunks) == 0
    print("\n✅ User isolation confirmed")


@pytest.mark.retrieval
@pytest.mark.slow
def test_citations_structure(retriever):
    _, citations = retriever.retrieve(
        query="MGNREGA wage employment rural households",
        user_id=TEST_USER,
    )
    assert len(citations) > 0
    for i, cit in enumerate(citations, start=1):
        assert cit.index == i
        assert cit.filename
        assert cit.chunk_id
        assert isinstance(cit.page_number, int)
        assert f"[{i}]" in cit.as_label()
        print(f"   {cit.as_label()}")
    print(f"\n✅ Citations structure valid")
