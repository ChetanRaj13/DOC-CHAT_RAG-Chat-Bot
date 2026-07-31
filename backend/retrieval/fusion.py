"""
Reciprocal Rank Fusion (RRF) for merging dense and BM25 ranked lists.

RRF formula: score(chunk) = sum over each list of 1 / (k + rank)
where rank is 1-indexed and k=60 (standard constant).

Why RRF instead of score averaging:
- Dense scores are cosine similarities (0.0 – 1.0)
- BM25 scores are unbounded positive floats
- These scales are incompatible for direct averaging
- RRF uses only rank positions, making it scale-invariant
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict

RRF_K = 60  # Standard constant from original RRF paper (Cormack et al. 2009)


@dataclass
class RankedChunk:
    """A chunk with its text and metadata, used internally during fusion."""
    chunk_id: str
    text: str
    metadata: dict = field(default_factory=dict)
    rrf_score: float = 0.0


def reciprocal_rank_fusion(
    dense_results: List[Dict],
    bm25_results: List[Dict],
    top_k: int = 20,
) -> List[RankedChunk]:
    """
    Merge two ranked lists using Reciprocal Rank Fusion.

    Args:
        dense_results: List of dicts with keys: chunk_id, text, metadata, score
                       Already ranked best-first (index 0 = rank 1).
        bm25_results:  Same structure, from BM25 search.
        top_k:         How many fused results to return.

    Returns:
        List of RankedChunk sorted by rrf_score descending, length <= top_k.
    """
    scores: Dict[str, float] = {}
    chunks: Dict[str, RankedChunk] = {}

    # Process dense results
    for rank, result in enumerate(dense_results, start=1):
        cid = result["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        if cid not in chunks:
            chunks[cid] = RankedChunk(
                chunk_id=cid,
                text=result["text"],
                metadata=result.get("metadata", {}),
            )

    # Process BM25 results
    for rank, result in enumerate(bm25_results, start=1):
        cid = result["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (RRF_K + rank)
        if cid not in chunks:
            chunks[cid] = RankedChunk(
                chunk_id=cid,
                text=result["text"],
                metadata=result.get("metadata", {}),
            )

    # Attach scores and sort
    for cid, score in scores.items():
        chunks[cid].rrf_score = score

    ranked = sorted(chunks.values(), key=lambda c: c.rrf_score, reverse=True)
    return ranked[:top_k]
