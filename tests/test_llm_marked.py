# tests/test_llm.py  (Section 8.3: added pytest markers)
# Logic unchanged from Section 5 — only markers added.

import uuid
import pytest
from datetime import datetime

from backend.embeddings.sentence_transformer import get_embedder
from backend.vectorstore.chroma import get_vector_store
from backend.models.schemas import TextChunk, ChunkMetadata, FileType
from backend.llm.pipeline import RAGPipeline

TEST_USER = "test_llm_user"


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
def pipeline():
    return RAGPipeline()


@pytest.fixture(scope="module", autouse=True)
def ingest_sample_chunk():
    embedder = get_embedder()
    store = get_vector_store()
    doc_id = str(uuid.uuid4())
    chunk = make_chunk(
        "The Rajasthan Platform-Based Gig Workers (Registration and Welfare) "
        "Act 2023 requires all aggregators operating in Rajasthan to register "
        "with the state welfare board within 60 days of commencing operations. "
        "Aggregators must contribute 1-2% of each transaction value to a "
        "dedicated gig workers' welfare fund. Workers cannot be deactivated "
        "from the platform without 14 days' written notice and a stated reason.",
        "gig_workers_act.pdf", doc_id, 3, 0, 5,
    )
    embeddings = embedder.embed_texts([chunk.text])
    store.add_chunks([chunk], embeddings)
    yield doc_id
    store.delete_document(doc_id, TEST_USER)


@pytest.mark.llm
def test_pipeline_initialises(pipeline):
    assert pipeline._retriever is not None
    assert pipeline._llm is not None
    print("\n✅ RAGPipeline initialised")


@pytest.mark.llm
@pytest.mark.slow
def test_grounded_answer_with_citations(pipeline):
    response = pipeline.generate_answer(
        query="What welfare fund contribution must aggregators make under the Rajasthan gig workers act?",
        user_id=TEST_USER,
        session_id=f"test-llm-session-{uuid.uuid4()}",
    )
    assert not response.is_no_context
    assert not response.is_error
    assert len(response.citations) > 0
    print(f"\n✅ Answer generated: {response.answer[:200]}...")


@pytest.mark.llm
@pytest.mark.slow
def test_zero_context_short_circuits(pipeline):
    response = pipeline.generate_answer(
        query="What is the capital of France?",
        user_id="user_with_no_documents_at_all_xyz",
        session_id=f"test-llm-session-{uuid.uuid4()}",
    )
    assert response.is_no_context is True
    assert response.citations == []
    assert "couldn't find any relevant information" in response.answer
    print(f"\n✅ Zero-context short-circuit confirmed")


@pytest.mark.llm
@pytest.mark.slow
def test_response_structure(pipeline):
    response = pipeline.generate_answer(
        query="When must aggregators register with the welfare board?",
        user_id=TEST_USER,
        session_id=f"test-llm-session-{uuid.uuid4()}",
    )
    d = response.as_dict()
    for key in ["answer", "citations", "is_thin_context", "is_no_context", "is_error"]:
        assert key in d
    print(f"\n✅ RAGResponse.as_dict() structure valid")
