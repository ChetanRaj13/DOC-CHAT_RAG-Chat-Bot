# tests/test_memory.py  (Section 8.3: added pytest markers)
# Logic unchanged from Section 6.1 — only markers added.

import uuid
import pytest
from datetime import datetime

from backend.embeddings.sentence_transformer import get_embedder
from backend.vectorstore.chroma import get_vector_store
from backend.models.schemas import TextChunk, ChunkMetadata, FileType
from backend.llm.pipeline import RAGPipeline
from backend.memory.history import ConversationHistory
from backend.memory.db import init_db

TEST_USER = "test_memory_user"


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


@pytest.fixture(scope="module")
def history():
    init_db()
    return ConversationHistory()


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
    embedder.embed_texts([chunk.text])
    embeddings = embedder.embed_texts([chunk.text])
    store.add_chunks([chunk], embeddings)
    yield doc_id
    store.delete_document(doc_id, TEST_USER)


@pytest.fixture
def fresh_session():
    sid = f"test-session-{uuid.uuid4()}"
    yield sid
    ConversationHistory().clear_session(sid)


@pytest.mark.memory
@pytest.mark.unit
def test_save_and_retrieve_turn(history, fresh_session):
    from backend.llm.response import RAGResponse
    fake_response = RAGResponse(answer="Test answer [1]", citations=[])
    history.save_turn(
        session_id=fresh_session,
        user_id=TEST_USER,
        query="Test question?",
        response=fake_response,
    )
    turns = history.get_recent_turns(session_id=fresh_session)
    assert len(turns) == 1
    assert turns[0].query == "Test question?"
    assert turns[0].answer == "Test answer [1]"
    print(f"\n✅ Turn saved and retrieved correctly")


@pytest.mark.memory
@pytest.mark.unit
def test_recent_turns_oldest_first_and_limited(history, fresh_session):
    from backend.llm.response import RAGResponse
    for i in range(5):
        history.save_turn(
            session_id=fresh_session,
            user_id=TEST_USER,
            query=f"Question {i}",
            response=RAGResponse(answer=f"Answer {i}", citations=[]),
        )
    turns = history.get_recent_turns(session_id=fresh_session, limit=3)
    assert len(turns) == 3
    assert turns[0].query == "Question 2"
    assert turns[1].query == "Question 3"
    assert turns[2].query == "Question 4"
    print(f"\n✅ Correct ordering and limit")


@pytest.mark.memory
@pytest.mark.slow
def test_followup_question_uses_history(pipeline, fresh_session):
    first = pipeline.generate_answer(
        query="What welfare fund contribution must aggregators make?",
        user_id=TEST_USER,
        session_id=fresh_session,
    )
    assert not first.is_no_context
    assert not first.is_error
    print(f"\n✅ First turn answered: {first.answer[:100]}...")

    followup = pipeline.generate_answer(
        query="What about written notice and deactivation from the platform?",
        user_id=TEST_USER,
        session_id=fresh_session,
    )
    assert not followup.is_no_context
    assert not followup.is_error
    assert "14" in followup.answer or "notice" in followup.answer.lower()
    print(f"✅ Follow-up answered using history: {followup.answer[:150]}...")

    turns = pipeline._history.get_recent_turns(session_id=fresh_session)
    assert len(turns) == 2
    print(f"✅ Both turns persisted")


@pytest.mark.memory
@pytest.mark.slow
def test_zero_context_not_saved_to_history(pipeline, fresh_session):
    response = pipeline.generate_answer(
        query="What is the capital of France?",
        user_id="user_with_no_documents_xyz",
        session_id=fresh_session,
    )
    assert response.is_no_context is True
    turns = pipeline._history.get_recent_turns(session_id=fresh_session)
    assert len(turns) == 0
    print(f"\n✅ Zero-context response correctly NOT saved to history")


@pytest.mark.memory
@pytest.mark.unit
def test_clear_session(history, fresh_session):
    from backend.llm.response import RAGResponse
    history.save_turn(
        session_id=fresh_session,
        user_id=TEST_USER,
        query="Will be cleared",
        response=RAGResponse(answer="...", citations=[]),
    )
    assert len(history.get_recent_turns(session_id=fresh_session)) == 1
    deleted = history.clear_session(fresh_session)
    assert deleted == 1
    assert len(history.get_recent_turns(session_id=fresh_session)) == 0
    print(f"\n✅ clear_session removed {deleted} turn(s)")
