"""
Cross-encoder re-ranker using ms-marco-MiniLM-L-6-v2.

Why cross-encoders beat bi-encoders for re-ranking:
- Bi-encoder (MiniLM embedder): encodes query and chunk independently,
  compares via cosine similarity. Fast but loses cross-attention signal.
- Cross-encoder: encodes (query, chunk) together, sees token interactions.
  Much more accurate, but too slow to run over the whole corpus.

Strategy: bi-encoder retrieves top 20 candidates cheaply, cross-encoder
re-ranks those 20 precisely. Best of both worlds.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
- ~85MB, Apache 2.0 license
- Trained on MS MARCO passage ranking (130M query-passage pairs)
- CPU-runnable, ~3-5s for 20 chunks on laptop hardware
- Output: raw logit (unbounded float), higher = more relevant
"""

from __future__ import annotations
from typing import List

from backend.core.logging import logger
from backend.retrieval.fusion import RankedChunk

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Reranker:
    """
    Wraps the cross-encoder model. Loaded once at retriever init.
    Re-used across all queries (model stays in memory).
    """

    def __init__(self) -> None:
        # LAZY import on purpose: sentence-transformers pulls in torch, which
        # adds ~500MB RSS on Linux just from `import`. This must only run when
        # the re-ranker is actually instantiated (ENABLE_RERANKER=true) — never
        # at module import, or the toggle would be pointless.
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            logger.warning(
                "sentence-transformers is not installed — cross-encoder "
                "re-ranking is unavailable. Either `pip install "
                "sentence-transformers` or set ENABLE_RERANKER=false. "
                "Falling back to RRF-fused results."
            )
            self._model = None
            return
        logger.info(f"Loading re-ranker model: {RERANKER_MODEL}")
        self._model = CrossEncoder(RERANKER_MODEL)
        logger.info("Re-ranker model loaded successfully")

    def rerank(
        self,
        query: str,
        chunks: List[RankedChunk],
        top_n: int = 5,
    ) -> List[RankedChunk]:
        """
        Re-score and re-sort chunks using the cross-encoder.

        Args:
            query:  The user's query string.
            chunks: Fused candidates from RRF (up to top_k).
            top_n:  How many to return after re-ranking (passed to LLM).

        Returns:
            top_n RankedChunk objects sorted by cross-encoder score descending.
            rrf_score field is overwritten with the cross-encoder logit.
        """
        if self._model is None:
            # sentence-transformers not installed (see __init__) — the fused
            # RRF order is already best-first, so just trim to top_n.
            logger.warning(
                "Re-ranker unavailable (sentence-transformers missing) — "
                "returning RRF-fused top_n chunks unchanged."
            )
            return chunks[:top_n]

        if not chunks:
            return []

        pairs = [(query, chunk.text) for chunk in chunks]
        scores: List[float] = self._model.predict(pairs).tolist()

        for chunk, score in zip(chunks, scores):
            chunk.rrf_score = score  # reuse field; now holds cross-encoder score

        reranked = sorted(chunks, key=lambda c: c.rrf_score, reverse=True)
        logger.debug(
            f"Re-ranker: top score={reranked[0].rrf_score:.3f}, "
            f"bottom score={reranked[-1].rrf_score:.3f} (before top_n cut)"
        )
        return reranked[:top_n]
