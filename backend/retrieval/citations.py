"""
Citation extractor.

After re-ranking, each surviving chunk carries full ChunkMetadata.
This module converts that metadata into structured Citation objects
that the LLM prompt and the UI can consume directly.

Citation format mirrors what NotebookLM shows:
  [1] filename.pdf — Page 4
  [2] report.docx — Page 12

The LLM is instructed (in Section 5) to reference citations by number
in its answer: "According to the report [1], ..."
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List

from backend.retrieval.fusion import RankedChunk


@dataclass
class Citation:
    """A single source reference extracted from a retrieved chunk."""
    index: int          # 1-based citation number shown to user
    chunk_id: str
    document_id: str
    filename: str
    file_type: str
    page_number: int    # 0 if not applicable (e.g. plain text files)
    chunk_index: int    # position of this chunk within the document
    total_chunks: int
    relevance_score: float  # cross-encoder score after re-ranking

    def as_label(self) -> str:
        """Human-readable short label: '[1] filename.pdf — Page 4'"""
        page_str = f" — Page {self.page_number}" if self.page_number > 0 else ""
        return f"[{self.index}] {self.filename}{page_str}"

    def as_dict(self) -> dict:
        """Serialisable dict for API responses and Streamlit UI."""
        return {
            "index": self.index,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "filename": self.filename,
            "file_type": self.file_type,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "total_chunks": self.total_chunks,
            "relevance_score": round(self.relevance_score, 4),
            "label": self.as_label(),
        }


def extract_citations(chunks: List[RankedChunk]) -> List[Citation]:
    """
    Convert re-ranked RankedChunk objects into Citation objects.

    Args:
        chunks: Re-ranked list from Reranker.rerank() — already top_n only.

    Returns:
        List of Citation, 1-indexed, in the same order as chunks
        (i.e. most relevant = [1]).
    """
    citations = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.metadata
        citations.append(Citation(
            index=i,
            chunk_id=chunk.chunk_id,
            document_id=meta.get("document_id", ""),
            filename=meta.get("filename", "unknown"),
            file_type=meta.get("file_type", ""),
            page_number=int(meta.get("page_number", 0)),
            chunk_index=int(meta.get("chunk_index", 0)),
            total_chunks=int(meta.get("total_chunks", 0)),
            relevance_score=chunk.rrf_score,
        ))
    return citations
