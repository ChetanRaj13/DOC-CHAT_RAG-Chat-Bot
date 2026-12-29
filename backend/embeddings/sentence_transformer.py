# backend/embeddings/sentence_transformer.py
#
# NOTE: Despite the filename, this embedder now runs the model via fastembed
# (ONNX Runtime) — NOT sentence-transformers / PyTorch. The module path and
# public names are kept identical so every existing consumer (retriever,
# ingestion, resume matcher, tests) works unchanged.
#
# Why the swap:
#   `import torch` + `import sentence_transformers` alone cost ~540MB RSS on
#   Linux — over Render's 512MB free-tier limit before any model loads. The
#   cross-encoder re-ranker was toggled off to save memory, but the embedder
#   still forced torch+transformers into every process. fastembed runs the
#   SAME all-MiniLM-L6-v2 model via ONNX Runtime (~30MB import, no torch),
#   producing near-identical embeddings (same model, same weights).

from __future__ import annotations
import os
from typing import Optional

from fastembed import TextEmbedding

from backend.embeddings.base import BaseEmbedder
from backend.core.config import settings
from backend.core.logging import logger

# Map the short config name to fastembed's model id. fastembed ships
# all-MiniLM-L6-v2 as an ONNX model (embedding dim 384, already normalized).
# Anything not in this map is passed through as-is (custom fastembed model ids).
FASTEMBED_MODEL_MAP = {
    "all-MiniLM-L6-v2": "sentence-transformers/all-MiniLM-L6-v2",
}


def _resolve_fastembed_model(model: str) -> str:
    return FASTEMBED_MODEL_MAP.get(model, model)


class SentenceTransformerEmbedder(BaseEmbedder):
    """fastembed (ONNX) embedder — same all-MiniLM-L6-v2 vectors, no torch."""

    def __init__(self):
        model_name = _resolve_fastembed_model(settings.embedding_model)
        logger.info(f"Loading ONNX embedding model: {model_name}")
        # lazy_load=True (fastembed default): the model file is only loaded
        # into memory on the first embed call, keeping boot RSS minimal.
        cache_dir = os.getenv("FASTEMBED_CACHE_PATH") or (
            "/tmp/fastembed_cache" if os.getenv("VERCEL") else None
        )
        kwargs = {"model_name": model_name}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        self._model = TextEmbedding(**kwargs)
        self._dim: Optional[int] = None
        logger.info("ONNX embedding model registered")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        # batch_size=32 matches the previous sentence-transformers batch size.
        # fastembed returns already-normalised vectors (norm == 1.0).
        vectors = self._model.embed(texts, batch_size=32)
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return next(self._model.embed([text])).tolist()

    @property
    def dimension(self) -> int:
        # fastembed has no public dim getter — probe once and cache.
        if self._dim is None:
            self._dim = len(self.embed_query("probe"))
        return self._dim


# Singleton — loaded once, reused everywhere
_embedder_instance = None

def get_embedder() -> SentenceTransformerEmbedder:
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = SentenceTransformerEmbedder()
    return _embedder_instance
