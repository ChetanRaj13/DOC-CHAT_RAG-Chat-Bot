# backend/models/schemas.py

from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional
from enum import Enum


class FileType(str, Enum):
    PDF  = "pdf"
    DOCX = "docx"
    TXT  = "txt"
    PPTX = "pptx"
    XLSX = "xlsx"
    MD   = "md"


class DocumentStatus(str, Enum):
    PENDING    = "pending"
    PROCESSING = "processing"
    READY      = "ready"
    FAILED     = "failed"


class DocumentMetadata(BaseModel):
    document_id:  str
    filename:     str
    file_type:    FileType
    file_size_kb: float
    file_hash:    str                  # SHA-256 for duplicate detection
    page_count:   Optional[int] = None
    uploaded_at:  datetime = Field(default_factory=datetime.utcnow)
    status:       DocumentStatus = DocumentStatus.PENDING
    error_message: Optional[str] = None


class ChunkMetadata(BaseModel):
    chunk_id:      str
    document_id:   str
    filename:      str
    file_type:     FileType
    page_number:   Optional[int] = None
    chunk_index:   int
    total_chunks:  int
    char_start:    int                 # character offset in original doc
    char_end:      int
    uploaded_at:   datetime
    user_id:       str = ""


class TextChunk(BaseModel):
    text:     str
    metadata: ChunkMetadata