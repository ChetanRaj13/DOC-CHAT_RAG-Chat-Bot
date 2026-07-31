# tests/test_workspaces.py  (Section 8.3: added pytest markers)
# Logic unchanged from Section 6.3 — only markers added.

import uuid
import pytest
from datetime import datetime

from backend.memory.documents import DocumentRegistry
from backend.memory.db import init_db
from backend.vectorstore.ingest import ingest_file
from backend.vectorstore.chroma import get_vector_store

TEST_USER = "test_workspace_user"


@pytest.fixture(scope="module")
def registry():
    init_db()
    return DocumentRegistry()


@pytest.fixture
def sample_doc_id():
    return str(uuid.uuid4())


@pytest.mark.workspaces
@pytest.mark.unit
def test_register_and_get_document(registry, sample_doc_id):
    registry.register_document(
        document_id=sample_doc_id,
        user_id=TEST_USER,
        filename="test_report.pdf",
        file_type="pdf",
        file_size_kb=128,
        page_count=5,
    )
    record = registry.get_document(document_id=sample_doc_id, user_id=TEST_USER)
    assert record is not None
    assert record.filename == "test_report.pdf"
    assert record.file_type == "pdf"
    assert record.page_count == 5
    assert record.status == "ready"
    print(f"\n✅ Document registered and retrieved: {record}")
    registry.delete_document_record(sample_doc_id, TEST_USER)


@pytest.mark.workspaces
@pytest.mark.unit
def test_list_documents_newest_first(registry):
    doc_ids = [str(uuid.uuid4()) for _ in range(3)]
    for i, doc_id in enumerate(doc_ids):
        registry.register_document(
            document_id=doc_id,
            user_id=TEST_USER,
            filename=f"doc_{i}.pdf",
            file_type="pdf",
            file_size_kb=100 + i,
        )
    documents = registry.list_documents(user_id=TEST_USER)
    filenames = [d.filename for d in documents]
    assert "doc_0.pdf" in filenames
    assert "doc_2.pdf" in filenames
    assert filenames.index("doc_2.pdf") < filenames.index("doc_0.pdf")
    print(f"\n✅ Listed {len(documents)} documents, newest first")
    for doc_id in doc_ids:
        registry.delete_document_record(doc_id, TEST_USER)


@pytest.mark.workspaces
@pytest.mark.unit
def test_user_isolation_in_listing(registry, sample_doc_id):
    registry.register_document(
        document_id=sample_doc_id,
        user_id=TEST_USER,
        filename="private_doc.pdf",
        file_type="pdf",
        file_size_kb=50,
    )
    other_docs = registry.list_documents(user_id="completely_different_user")
    assert "private_doc.pdf" not in [d.filename for d in other_docs]
    print(f"\n✅ User isolation confirmed")
    registry.delete_document_record(sample_doc_id, TEST_USER)


@pytest.mark.workspaces
@pytest.mark.unit
def test_get_document_respects_user_scope(registry, sample_doc_id):
    registry.register_document(
        document_id=sample_doc_id,
        user_id=TEST_USER,
        filename="scoped_doc.pdf",
        file_type="pdf",
        file_size_kb=75,
    )
    result = registry.get_document(document_id=sample_doc_id, user_id="attacker_user")
    assert result is None
    print(f"\n✅ get_document correctly returned None for wrong user_id")
    registry.delete_document_record(sample_doc_id, TEST_USER)


@pytest.mark.workspaces
@pytest.mark.unit
def test_delete_document_record(registry, sample_doc_id):
    registry.register_document(
        document_id=sample_doc_id,
        user_id=TEST_USER,
        filename="to_delete.pdf",
        file_type="pdf",
        file_size_kb=60,
    )
    assert registry.get_document(sample_doc_id, TEST_USER) is not None
    deleted = registry.delete_document_record(sample_doc_id, TEST_USER)
    assert deleted is True
    assert registry.get_document(sample_doc_id, TEST_USER) is None
    print(f"\n✅ Document record deleted successfully")


@pytest.mark.workspaces
@pytest.mark.slow
def test_ingest_file_auto_registers_document(registry):
    import io
    from reportlab.pdfgen import canvas
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer)
    c.drawString(100, 750, "This is a test document for workspace registration.")
    c.drawString(100, 730, "It contains sample text content for ingestion testing purposes.")
    c.drawString(100, 710, "The content needs to be long enough to form at least one valid chunk.")
    c.save()
    pdf_bytes = buffer.getvalue()

    result = ingest_file(
        file_bytes=pdf_bytes,
        filename="workspace_test.pdf",
        existing_hashes=set(),
        user_id=TEST_USER,
    )
    document_id = result["document_id"]
    record = registry.get_document(document_id=document_id, user_id=TEST_USER)
    assert record is not None
    assert record.filename == "workspace_test.pdf"
    assert record.status == "ready"
    print(f"\n✅ ingest_file() auto-registered document: {record}")

    registry.delete_document_record(document_id, TEST_USER)
    get_vector_store().delete_document(document_id, TEST_USER)
