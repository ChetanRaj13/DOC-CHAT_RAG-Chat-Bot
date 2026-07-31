"""
Abstract base class for LLM providers.

Matches the existing pattern in backend/embeddings/base.py and
backend/vectorstore/base.py — swap providers without refactoring
callers. Groq is the only implementation for now; Ollama can be
added later behind this same interface.
"""

from __future__ import annotations
from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """Abstract interface for any chat-completion LLM provider."""

    @abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> str:
        """
        Generate a completion given a system and user prompt.

        Args:
            system_prompt: Fixed instructions sent as the system message.
            user_prompt:   The assembled context + question.
            temperature:   Sampling temperature. Low (0.1) for factual RAG.
            max_tokens:    Maximum tokens in the response.

        Returns:
            The generated text response.

        Raises:
            Implementations should raise a RuntimeError (or subclass) on
            failure after exhausting internal retries, so callers can
            catch a single exception type.
        """
        raise NotImplementedError
