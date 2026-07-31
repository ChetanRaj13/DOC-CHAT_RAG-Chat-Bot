"""
RAGResponse — the final output object returned by the LLM pipeline.

This is what the API layer (and eventually Streamlit UI) consumes.
Designed to carry everything needed to render an answer with citations,
plus flags so the UI/API can show appropriate warnings.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List

from backend.retrieval.citations import Citation


@dataclass
class RAGResponse:
    """
    Final response object for a single query.

    Attributes:
        answer:           The LLM-generated answer text (or hardcoded fallback).
        citations:        List of Citation objects backing the answer.
        is_thin_context:  True if retrieval succeeded but confidence was low
                           (top re-ranked score below threshold).
        is_no_context:    True if zero chunks were retrieved at all —
                           answer will be a hardcoded message, no LLM was called.
        is_error:         True if the Groq API call failed after retries.
        used_citations:   True if the answer text contains at least one [n]
                           marker matching a citation. False = LLM ignored the
                           citation instruction (logged as a warning upstream).
        raw_llm_response: The unmodified text returned by Groq, before any
                           caveat text was prepended. Useful for debugging.
    """
    answer: str
    citations: List[Citation] = field(default_factory=list)
    is_thin_context: bool = False
    is_no_context: bool = False
    is_error: bool = False
    used_citations: bool = True
    raw_llm_response: str = ""

    def as_dict(self) -> dict:
        """Serialisable dict for API responses."""
        return {
            "answer": self.answer,
            "citations": [c.as_dict() for c in self.citations],
            "is_thin_context": self.is_thin_context,
            "is_no_context": self.is_no_context,
            "is_error": self.is_error,
            "used_citations": self.used_citations,
        }
