# backend/embeddings/base.py

from abc import ABC, abstractmethod
import numpy as np


class BaseEmbedder(ABC):

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts. Returns list of vectors."""
        pass

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding vector size."""
        pass