"""
BM25 index builder and searcher.

BM25 (Best Match 25) is a classical keyword-based ranking function.
It scores documents based on term frequency and inverse document frequency,
with length normalisation. Complements dense search by catching exact
keyword matches that semantic search can miss.

We rebuild the index on every query call (Option A — see design notes).
At typical RAG scale (hundreds to low thousands of chunks), this takes
5-50ms and is not a bottleneck compared to the cross-encoder (~3-5s).

Section 6.2 (multi-document chat): build() now accepts an optional
document_ids filter, applied with the same $and/$in where-clause pattern
used by ChromaVectorStore and Retriever, so BM25 stays scoped to the same
subset of documents as dense search when document_ids is provided.
"""

from __future__ import annotations
import re
from typing import List, Dict, Optional, TYPE_CHECKING

from rank_bm25 import BM25Okapi

from backend.core.logging import logger

if TYPE_CHECKING:
    from backend.vectorstore.chroma import ChromaVectorStore

logger = logger


def _tokenise(text: str) -> List[str]:
    """
    Simple whitespace + punctuation tokeniser.

    Lowercases, strips punctuation, splits on whitespace.
    Keeps numbers intact (important for policy docs, financial figures).
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)  # replace punctuation with space
    tokens = text.split()
    return tokens if tokens else [""]  # BM25Okapi breaks on empty token list


def _build_where_filter(user_id: str, document_ids: Optional[List[str]] = None) -> dict:
    """
    Same filter-building logic as retriever.py and ChromaVectorStore,
    duplicated here (rather than imported) to keep BM25Index usable
    standalone without a circular import on retriever.py.
    """
    conditions = [{"user_id": {"$eq": user_id}}]

    if document_ids and len(document_ids) == 1:
        conditions.append({"document_id": {"$eq": document_ids[0]}})
    elif document_ids and len(document_ids) > 1:
        conditions.append({"document_id": {"$in": document_ids}})

    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


class BM25Index:
    """
    Builds a BM25 index from all chunks stored in ChromaDB for a given user
    (optionally scoped to specific documents), then supports query-time
    retrieval returning RRF-compatible dicts.
    """

    def __init__(
        self,
        vectorstore: "ChromaVectorStore",
        user_id: str,
        document_ids: Optional[List[str]] = None,
    ):
        self._vectorstore = vectorstore
        self._user_id = user_id
        self._document_ids = document_ids
        self._chunk_ids: List[str] = []
        self._texts: List[str] = []
        self._metadatas: List[dict] = []
        self._bm25: BM25Okapi | None = None

    def build(self) -> None:
        """
        Fetch all matching chunks from ChromaDB and build the BM25 index.
        Called fresh on every retrieval request (Option A).
        """
        collection = self._vectorstore._collection  # access underlying collection

        where_filter = _build_where_filter(self._user_id, self._document_ids)

        results = collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
        )

        documents: List[str] = results.get("documents") or []
        metadatas: List[dict] = results.get("metadatas") or []
        ids: List[str] = results.get("ids") or []

        if not documents:
            scope_note = f", document_ids={self._document_ids}" if self._document_ids else ""
            logger.warning(f"BM25: no chunks found for user '{self._user_id}'{scope_note}")
            self._bm25 = None
            return

        self._chunk_ids = ids
        self._texts = documents
        self._metadatas = metadatas

        tokenised = [_tokenise(t) for t in documents]
        self._bm25 = BM25Okapi(tokenised)
        logger.debug(f"BM25: indexed {len(documents)} chunks for user '{self._user_id}'")

    def search(self, query: str, top_k: int = 20) -> List[Dict]:
        """
        Search the BM25 index and return top_k results in RRF-compatible format.

        Returns:
            List of dicts: {chunk_id, text, metadata, score}
            Already sorted best-first. Empty list if index not built.
        """
        if self._bm25 is None:
            logger.warning("BM25 search called but index is empty — returning []")
            return []

        query_tokens = _tokenise(query)
        raw_scores = self._bm25.get_scores(query_tokens)  # ndarray, one score per chunk

        # Pair scores with chunk data and sort
        scored = sorted(
            zip(raw_scores, self._chunk_ids, self._texts, self._metadatas),
            key=lambda x: x[0],
            reverse=True,
        )

        results = []
        for score, cid, text, meta in scored[:top_k]:
            results.append({
                "chunk_id": cid,
                "text": text,
                "metadata": meta,
                "score": float(score),
            })

        return results
