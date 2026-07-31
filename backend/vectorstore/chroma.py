# backend/vectorstore/chroma.py

import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import Optional
from datetime import datetime

from backend.vectorstore.base import BaseVectorStore, SearchResult
from backend.models.schemas import TextChunk, ChunkMetadata, FileType
from backend.core.config import settings
from backend.core.logging import logger


class ChromaVectorStore(BaseVectorStore):

    COLLECTION_NAME = "documents"

    def __init__(self):
        self._client = chromadb.PersistentClient(
            path=str(settings.vectorstore_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # cosine similarity
        )
        logger.info(
            f"ChromaDB initialised — "
            f"{self._collection.count()} chunks in store"
        )

    def add_chunks(
        self,
        chunks:     list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return

        ids        = [c.metadata.chunk_id   for c in chunks]
        documents  = [c.text                for c in chunks]
        metadatas  = [self._serialize_metadata(c) for c in chunks]

        # Chroma accepts max 5461 items per call — batch if needed
        batch_size = 500
        for i in range(0, len(chunks), batch_size):
            self._collection.add(
                ids=        ids[i:i+batch_size],
                embeddings= embeddings[i:i+batch_size],
                documents=  documents[i:i+batch_size],
                metadatas=  metadatas[i:i+batch_size],
            )

        logger.info(f"Added {len(chunks)} chunks to ChromaDB")

    def search(
        self,
        query_embedding: list[float],
        user_id:         str,
        top_k:           int = 5,
        document_ids:    Optional[list[str]] = None,
    ) -> list[SearchResult]:

        where = self._build_where_filter(user_id, document_ids)
        
        # ChromaDB requires n_results <= collection count
        total_count = self._collection.count()
        if total_count == 0:
            return []
        actual_top_k = min(top_k, total_count)

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=actual_top_k,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error(f"ChromaDB search error: {e}")
            return []

        search_results = []
        if not results["ids"] or not results["ids"][0]:
            return []

        for rank, (chunk_id, doc, meta, distance) in enumerate(zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            # Chroma cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score 0-1
            score = 1 - (distance / 2)

            chunk = self._deserialize_chunk(doc, meta)
            search_results.append(
                SearchResult(chunk=chunk, score=score, rank=rank)
            )

        return search_results

    def delete_document(
        self,
        document_id: str,
        user_id:     str,
    ) -> None:
        self._collection.delete(
            where={"$and": [
                {"document_id": {"$eq": document_id}},
                {"user_id":     {"$eq": user_id}},
            ]}
        )
        logger.info(f"Deleted document {document_id} from ChromaDB")

    def get_document_ids(self, user_id: str) -> list[str]:
        results = self._collection.get(
            where={"user_id": {"$eq": user_id}},
            include=["metadatas"],
        )
        seen = set()
        doc_ids = []
        for meta in results["metadatas"]:
            did = meta.get("document_id")
            if did and did not in seen:
                seen.add(did)
                doc_ids.append(did)
        return doc_ids

    def document_exists(
        self,
        document_id: str,
        user_id:     str,
    ) -> bool:
        results = self._collection.get(
            where={"$and": [
                {"document_id": {"$eq": document_id}},
                {"user_id":     {"$eq": user_id}},
            ]},
            limit=1,
            include=["metadatas"],
        )
        return len(results["ids"]) > 0

    def get_chunk_count(
        self,
        user_id:     str,
        document_id: Optional[str] = None,
    ) -> int:
        where = self._build_where_filter(user_id, [document_id] if document_id else None)
        results = self._collection.get(where=where, include=[])
        return len(results["ids"])

    # ── Private helpers ────────────────────────────────────────────────

    def _build_where_filter(
        self,
        user_id:      str,
        document_ids: Optional[list[str]] = None,
    ) -> Optional[dict]:
        conditions = [{"user_id": {"$eq": user_id}}]

        if document_ids and len(document_ids) == 1:
            conditions.append({"document_id": {"$eq": document_ids[0]}})
        elif document_ids and len(document_ids) > 1:
            conditions.append({"document_id": {"$in": document_ids}})

        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def _serialize_metadata(self, chunk: TextChunk) -> dict:
        """Chroma only stores str/int/float/bool — flatten metadata."""
        m = chunk.metadata
        return {
            "chunk_id":    m.chunk_id,
            "document_id": m.document_id,
            "filename":    m.filename,
            "file_type":   m.file_type.value,
            "page_number": m.page_number or 0,
            "chunk_index": m.chunk_index,
            "total_chunks":m.total_chunks,
            "char_start":  m.char_start,
            "char_end":    m.char_end,
            "uploaded_at": m.uploaded_at.isoformat(),
            "user_id": chunk.metadata.user_id,   # set externally per upload
        }

    def _deserialize_chunk(self, text: str, meta: dict) -> TextChunk:
        return TextChunk(
            text=text,
            metadata=ChunkMetadata(
                chunk_id=    meta["chunk_id"],
                document_id= meta["document_id"],
                filename=    meta["filename"],
                file_type=   FileType(meta["file_type"]),
                page_number= meta["page_number"] or None,
                chunk_index= meta["chunk_index"],
                total_chunks=meta["total_chunks"],
                char_start=  meta["char_start"],
                char_end=    meta["char_end"],
                uploaded_at= datetime.fromisoformat(meta["uploaded_at"]),
            )
        )


# Singleton
_store_instance = None

def get_vector_store() -> ChromaVectorStore:
    global _store_instance
    if _store_instance is None:
        _store_instance = ChromaVectorStore()
    return _store_instance