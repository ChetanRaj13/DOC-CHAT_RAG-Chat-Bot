# tests/test_ingestion.py  (Section 8.3: added pytest markers)
# Logic unchanged from Section 2 — only markers added.

import pytest
from backend.ingestion.cleaner import clean_text, is_meaningful
from backend.ingestion.chunker import chunk_document
from backend.models.schemas import FileType
from datetime import datetime


@pytest.mark.ingestion
@pytest.mark.unit
def test_clean_text():
    dirty = "Hello   world\n\n\n\nThis is   a test."
    clean = clean_text(dirty)
    assert "   " not in clean
    assert "\n\n\n" not in clean
    print("✅ clean_text passed")


@pytest.mark.ingestion
@pytest.mark.unit
def test_chunker():
    sample_text = "This is a sentence. " * 100  # ~2000 chars
    chunks = chunk_document(
        text=        sample_text,
        document_id= "test-123",
        filename=    "test.pdf",
        file_type=   FileType.PDF,
        uploaded_at= datetime.utcnow(),
        page_count=  5,
    )
    assert len(chunks) > 1
    assert all(len(c.text) <= 1000 for c in chunks)
    print(f"✅ chunker passed — {len(chunks)} chunks created")


@pytest.mark.ingestion
@pytest.mark.unit
def test_duplicate_detection():
    import hashlib
    content = b"sample file content"
    h = hashlib.sha256(content).hexdigest()
    assert len(h) == 64
    print(f"✅ hash works — {h[:16]}...")


if __name__ == "__main__":
    test_clean_text()
    test_chunker()
    test_duplicate_detection()
