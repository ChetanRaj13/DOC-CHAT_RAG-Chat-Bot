# backend/vectorstore/base.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
from backend.models.schemas import TextChunk


@dataclass
class SearchResult:
    chunk:    TextChunk
    score:    float        # similarity score 0-1
    rank:     int


class BaseVectorStore(ABC):

    @abstractmethod
    def add_chunks(
        self,
        chunks:     list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Store chunks with their embeddings."""
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: list[float],
        user_id:         str,
        top_k:           int = 5,
        document_ids:    Optional[list[str]] = None,
    ) -> list[SearchResult]:
        """
        Search for similar chunks.
        Always filters by user_id.
        Optionally filter to specific document_ids.
        """
        pass

    @abstractmethod
    def delete_document(
        self,
        document_id: str,
        user_id:     str,
    ) -> None:
        """Delete all chunks for a document."""
        pass

    @abstractmethod
    def get_document_ids(self, user_id: str) -> list[str]:
        """List all document_ids for a user."""
        pass

    @abstractmethod
    def document_exists(
        self,
        document_id: str,
        user_id:     str,
    ) -> bool:
        pass

    @abstractmethod
    def get_chunk_count(
        self,
        user_id:     str,
        document_id: Optional[str] = None,
    ) -> int:
        pass