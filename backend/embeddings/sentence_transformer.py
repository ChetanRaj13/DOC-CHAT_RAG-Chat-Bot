# backend/embeddings/sentence_transformer.py

from sentence_transformers import SentenceTransformer
from backend.embeddings.base import BaseEmbedder
from backend.core.config import settings
from backend.core.logging import logger


class SentenceTransformerEmbedder(BaseEmbedder):

    def __init__(self):
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        self._model = SentenceTransformer(settings.embedding_model)
        logger.info("Embedding model loaded successfully")

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(
            texts,
            batch_size=32,          # process 32 chunks at a time
            show_progress_bar=False,
            normalize_embeddings=True,  # needed for cosine similarity
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self._model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return embedding.tolist()

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()


# Singleton — loaded once, reused everywhere
_embedder_instance = None

def get_embedder() -> SentenceTransformerEmbedder:
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = SentenceTransformerEmbedder()
    return _embedder_instance