"""
Main Retriever class — orchestrates the full retrieval pipeline:

  1. Embed query (MiniLM bi-encoder)
  2. Dense search in ChromaDB (top_k results)
  3. BM25 search over user's chunks (top_k results)
  4. Reciprocal Rank Fusion -> merged top_k
  5. Cross-encoder re-ranking -> top_n
  6. Citation extraction

The Retriever is initialised once (e.g. at FastAPI startup) and
reused across all queries. Only the BM25 index is rebuilt per query.

Section 6.2 (multi-document chat): both dense search and BM25 now accept
an optional document_ids filter, using the same $and/$in where-clause
pattern as ChromaVectorStore._build_where_filter, so a query can be scoped
to a subset of a user's documents instead of always searching everything.
"""

from __future__ import annotations
from typing import List, Tuple, Optional

from backend.core.config import settings
from backend.core.logging import logger
from backend.embeddings.sentence_transformer import get_embedder
from backend.vectorstore.chroma import get_vector_store
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.fusion import reciprocal_rank_fusion, RankedChunk
from backend.retrieval.reranker import Reranker
from backend.retrieval.citations import Citation, extract_citations

logger = logger


def _build_where_filter(user_id: str, document_ids: Optional[List[str]] = None) -> dict:
    """
    Build a ChromaDB where clause, mirroring ChromaVectorStore._build_where_filter
    exactly (same $and / $eq / $in structure) so dense search and BM25 stay
    consistent with the rest of the codebase's filtering behaviour.

    ChromaDB requires a where dict to have exactly one top-level operator,
    so user_id and document_id conditions must both live INSIDE the $and
    list rather than as sibling keys.
    """
    conditions = [{"user_id": {"$eq": user_id}}]

    if document_ids and len(document_ids) == 1:
        conditions.append({"document_id": {"$eq": document_ids[0]}})
    elif document_ids and len(document_ids) > 1:
        conditions.append({"document_id": {"$in": document_ids}})

    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _chroma_results_to_dicts(
    ids: List[str],
    documents: List[str],
    metadatas: List[dict],
    distances: List[float],
) -> List[dict]:
    """
    Convert ChromaDB query() output into the flat dict format expected by RRF.

    ChromaDB returns cosine *distance* (0=identical, 2=opposite).
    We convert to similarity: score = 1 - distance/2  -> range [0, 1].
    Results are already sorted best-first by ChromaDB.
    """
    results = []
    for cid, doc, meta, dist in zip(ids, documents, metadatas, distances):
        results.append({
            "chunk_id": cid,
            "text": doc,
            "metadata": meta or {},
            "score": round(1.0 - dist / 2.0, 4),
        })
    return results


class Retriever:
    """
    Full hybrid retrieval pipeline with re-ranking.

    Usage:
        retriever = Retriever()
        chunks, citations = retriever.retrieve(query="...", user_id="chetan")
        # Or scoped to specific documents:
        chunks, citations = retriever.retrieve(
            query="...", user_id="chetan", document_ids=["doc-123", "doc-456"]
        )
    """

    def __init__(self) -> None:
        self._embedder = get_embedder()
        self._vectorstore = get_vector_store()
        if settings.enable_reranker:
            self._reranker = Reranker()
            logger.info("Retriever initialised (embedder + vectorstore + reranker ready)")
        else:
            # RAM-constrained deployment (ENABLE_RERANKER=false): skip loading
            # the cross-encoder entirely so its ~85MB weights never enter memory.
            # Retrieval falls back to the RRF-fused hybrid results.
            self._reranker = None
            logger.info("Retriever initialised (embedder + vectorstore ready, "
                        "cross-encoder reranker DISABLED)")

    def retrieve(
        self,
        query: str,
        user_id: str,
        document_ids: Optional[List[str]] = None,
        top_k: int | None = None,
        rerank_top_n: int | None = None,
        score_threshold: float | None = None,
    ) -> Tuple[List[RankedChunk], List[Citation]]:
        """
        Run the full retrieval pipeline for a user query.

        Args:
            query:           User's natural language question.
            user_id:         Filters results to this user's documents only.
            document_ids:    Optional list of document IDs to scope the
                              search to (Section 6.2). None (default) searches
                              across all of the user's documents, matching
                              prior behaviour exactly.
            top_k:           Chunks to retrieve from each source before fusion.
                              Defaults to settings.RETRIEVAL_TOP_K (20).
            rerank_top_n:    Chunks to keep after re-ranking, passed to LLM.
                              Defaults to settings.RETRIEVAL_RERANK_TOP_N (5).
            score_threshold: Drop re-ranked chunks below this cross-encoder
                              score. Defaults to settings.RETRIEVAL_SCORE_THRESHOLD.

        Returns:
            (chunks, citations) — re-ranked RankedChunk list + Citation list,
            both in the same order (index 0 = most relevant).
        """
        k = top_k or settings.RETRIEVAL_TOP_K
        n = rerank_top_n or settings.RETRIEVAL_RERANK_TOP_N
        threshold = score_threshold if score_threshold is not None \
            else settings.RETRIEVAL_SCORE_THRESHOLD

        scope_note = f", document_ids={document_ids}" if document_ids else ""
        logger.info(f"Retrieval: query='{query[:60]}...', user='{user_id}'{scope_note}, "
                    f"top_k={k}, rerank_top_n={n}")

        where_filter = _build_where_filter(user_id, document_ids)

        # ── Step 1: Embed query ────────────────────────────────────────────
        query_embedding = self._embedder.embed_query(query)

        # ── Step 2: Dense search ───────────────────────────────────────────
        # Note: we don't pre-check _collection.count() before calling query().
        # ChromaDB's count() can lag immediately after add_chunks() in
        # persistent mode (a known consistency quirk), which previously
        # caused dense search to be skipped right after fresh writes even
        # though the data was actually present. query() handles small or
        # newly-written collections correctly on its own.
        try:
            chroma_result = self._vectorstore._collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
            dense_results = _chroma_results_to_dicts(
                ids=chroma_result["ids"][0],
                documents=chroma_result["documents"][0],
                metadatas=chroma_result["metadatas"][0],
                distances=chroma_result["distances"][0],
            )
        except Exception as e:
            logger.warning(f"Dense search returned no results or failed: {e}")
            dense_results = []
        logger.debug(f"Dense search: {len(dense_results)} results")

        # ── Step 3: BM25 search ────────────────────────────────────────────
        bm25 = BM25Index(
            vectorstore=self._vectorstore,
            user_id=user_id,
            document_ids=document_ids,
        )
        bm25.build()
        bm25_results = bm25.search(query=query, top_k=k)
        logger.debug(f"BM25 search: {len(bm25_results)} results")

        # ── Step 4: Reciprocal Rank Fusion ─────────────────────────────────
        fused: List[RankedChunk] = reciprocal_rank_fusion(
            dense_results=dense_results,
            bm25_results=bm25_results,
            top_k=k,
        )
        logger.debug(f"After RRF fusion: {len(fused)} unique chunks")

        # ── Step 5: Cross-encoder re-ranking ───────────────────────────────
        # Skipped when ENABLE_RERANKER=false (RAM-constrained deploy): the
        # fused RRF results are returned directly, trimmed to rerank_top_n.
        if self._reranker is not None:
            reranked: List[RankedChunk] = self._reranker.rerank(
                query=query,
                chunks=fused,
                top_n=n,
            )
            stage_note = "re-ranking"
        else:
            reranked = fused[:n]
            stage_note = "RRF fusion (reranker disabled)"

        # Apply score threshold
        if threshold is not None:
            before = len(reranked)
            reranked = [c for c in reranked if c.rrf_score >= threshold]
            if len(reranked) < before:
                logger.debug(
                    f"Score threshold {threshold} removed "
                    f"{before - len(reranked)} chunks"
                )

        logger.info(f"Retrieval complete: {len(reranked)} chunks after {stage_note}")

        # ── Step 6: Citations ──────────────────────────────────────────────
        citations = extract_citations(reranked)

        return reranked, citations
