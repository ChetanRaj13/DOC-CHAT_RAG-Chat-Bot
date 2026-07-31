"""
RAG pipeline orchestrator — wires Retriever (Section 4) + GroqLLM (Section 5)
+ ConversationHistory (Section 6.1) into a single generate_answer() call.

Decision logic implemented here:
1. Zero chunks retrieved -> short-circuit, hardcoded message, NO Groq call.
   (No turn is saved in this case -- see note below.)
2. Chunks retrieved but top score < threshold -> still call Groq, but prepend
   a "thin context" caveat to the answer.
3. Groq call fails after retries -> return an error RAGResponse instead of
   raising, so the API layer always gets a usable response object.
4. After generation, check whether the answer contains at least one [n]
   citation marker. If not, log a warning (prompt may need tuning) but
   still return the answer -- we don't want to block the user over this.
5. (Section 6.1) Before generation, fetch the last N turns for this session
   and include them in the prompt. After generation, save the new turn --
   but only for turns that actually produced a real answer (skip saving
   on zero-context short-circuits, so a string of "I don't know" replies
   doesn't pollute history and get fed back into future prompts).
"""

from __future__ import annotations
import re

from backend.core.config import settings
from backend.core.logging import logger
from backend.retrieval.retriever import Retriever
from backend.llm.groq_llm import GroqLLM, GroqLLMError
from backend.llm.prompt_builder import SYSTEM_PROMPT, build_user_prompt
from backend.llm.response import RAGResponse
from backend.memory.db import init_db
from backend.memory.history import ConversationHistory

NO_CONTEXT_MESSAGE = (
    "I couldn't find any relevant information in your uploaded documents "
    "to answer this question. Try rephrasing, or upload a document that "
    "covers this topic."
)

THIN_CONTEXT_CAVEAT = (
    "Note: the available sources only partially cover this question. "
    "The answer below may be incomplete.\n\n"
)

CITATION_MARKER_PATTERN = re.compile(r"\[(\d+)\]")


class RAGPipeline:
    """
    Orchestrates retrieval + generation + conversation memory for a query.

    Usage:
        pipeline = RAGPipeline()
        response = pipeline.generate_answer(
            query="...", user_id="...", session_id="...",
        )
    """

    def __init__(self) -> None:
        self._retriever = Retriever()
        self._llm = GroqLLM()
        self._history = ConversationHistory()
        init_db()  # idempotent — creates conversation_turns table if missing
        logger.info("RAGPipeline initialised (retriever + LLM + memory ready)")

    def generate_answer(
        self,
        query: str,
        user_id: str,
        session_id: str,
        document_ids: list[str] | None = None,
    ) -> RAGResponse:
        """
        Run the full pipeline: history -> retrieve -> check coverage ->
        generate -> save turn -> assemble.

        Args:
            query:        User's natural language question.
            user_id:      Filters retrieval to this user's documents.
            session_id:   Conversation this turn belongs to. Used to fetch
                          recent history and to save this turn afterward.
            document_ids: Optional list of document IDs to scope retrieval
                          to (Section 6.2 multi-document chat). None searches
                          across all of the user's documents.

        Returns:
            RAGResponse -- always returned, never raises. Errors are
            represented via is_error=True rather than exceptions, so
            the API layer doesn't need a try/except around this call.
        """
        # ── Fetch recent history for this session (Section 6.1) ────────────
        recent_turns = self._history.get_recent_turns(session_id=session_id)
        if recent_turns:
            logger.debug(f"Including {len(recent_turns)} prior turns in prompt")

        chunks, citations = self._retriever.retrieve(
            query=query,
            user_id=user_id,
            document_ids=document_ids,
        )

        # ── Case 1: zero chunks — short-circuit, no Groq call ──────────────
        if not chunks:
            logger.info(f"No chunks retrieved for query — short-circuiting. "
                        f"user='{user_id}'")
            # Not saved to history: a string of "couldn't find anything"
            # replies adds no useful context for future turns and would
            # just get fed back into the prompt as noise.
            return RAGResponse(
                answer=NO_CONTEXT_MESSAGE,
                citations=[],
                is_no_context=True,
            )

        # ── Case 2: determine thin-context status ──────────────────────────
        # Chunk-count based, not score-based: cross-encoder logits are raw
        # and uncalibrated (routinely negative for genuinely correct matches,
        # confirmed during Section 6.2 testing), so an absolute score cutoff
        # is unreliable. Few surviving chunks after re-ranking is a more
        # honest signal of weak/uncorroborated context.
        is_thin = len(chunks) < settings.LLM_THIN_CONTEXT_MIN_CHUNKS
        if is_thin:
            logger.info(
                f"Thin context detected: only {len(chunks)} chunk(s) survived "
                f"re-ranking (minimum: {settings.LLM_THIN_CONTEXT_MIN_CHUNKS})"
            )

        # ── Case 3: call the LLM ────────────────────────────────────────────
        user_prompt = build_user_prompt(
            query=query,
            chunks=chunks,
            citations=citations,
            history=recent_turns,
        )

        try:
            raw_answer = self._llm.generate(
                system_prompt=SYSTEM_PROMPT,
                user_prompt=user_prompt,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_TOKENS,
            )
        except GroqLLMError as e:
            logger.error(f"LLM generation failed: {e}")
            error_response = RAGResponse(
                answer=(
                    "I'm having trouble generating a response right now. "
                    "Please try again in a moment."
                ),
                citations=citations,
                is_error=True,
            )
            # Not saved to history either — an error response shouldn't be
            # replayed as if it were a real answer in future turns.
            return error_response

        # ── Citation usage check ────────────────────────────────────────────
        cited_indices = {int(n) for n in CITATION_MARKER_PATTERN.findall(raw_answer)}
        used_citations = bool(cited_indices)
        if not used_citations:
            logger.warning(
                "LLM response contains no [n] citation markers — "
                "prompt may need tuning. Returning answer anyway."
            )

        # ── Filter citations to what the model actually referenced ─────────
        # `citations` here is always exactly RETRIEVAL_RERANK_TOP_N chunks —
        # the full retrieved-and-reranked set, regardless of answer length.
        # Showing all of them every time (previously what happened) means a
        # one-sentence answer and a five-paragraph answer both show the same
        # fixed source count. Filtering to cited_indices shows only the
        # chunks the model actually cited inline. Citation.index is left
        # unchanged (not renumbered) so the Sources panel's numbers still
        # match the [n] markers visible in the answer text. If the model
        # emitted no markers at all, there's no usage signal to filter on —
        # fall back to the full set rather than showing zero sources for an
        # answer that's still genuinely grounded in retrieved context.
        used_citation_list = (
            [c for c in citations if c.index in cited_indices]
            if used_citations
            else citations
        )
        logger.info(
            f"Citations: {len(citations)} retrieved, "
            f"{sorted(cited_indices) if used_citations else 'none — showing all retrieved'} "
            f"cited inline, {len(used_citation_list)} shown in response"
        )

        # ── Assemble final answer (prepend caveat if thin) ──────────────────
        final_answer = (THIN_CONTEXT_CAVEAT + raw_answer) if is_thin else raw_answer

        response = RAGResponse(
            answer=final_answer,
            citations=used_citation_list,
            is_thin_context=is_thin,
            used_citations=used_citations,
            raw_llm_response=raw_answer,
        )

        # ── Save this turn (Section 6.1) ────────────────────────────────────
        self._history.save_turn(
            session_id=session_id,
            user_id=user_id,
            query=query,
            response=response,
        )

        return response
