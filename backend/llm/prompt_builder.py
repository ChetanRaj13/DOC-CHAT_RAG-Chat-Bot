"""
Prompt construction for the RAG pipeline.

Three parts:
1. SYSTEM_PROMPT — fixed instructions: cite sources, stay grounded in context,
   acknowledge gaps honestly. Sent once per request as the system message.
2. _format_history_block() — formats recent conversation turns (Section 6.1)
   so the LLM has short-term memory of the conversation so far.
3. build_user_prompt() — assembles history (if any) + numbered context block
   + the current question into the user message.

Citation numbering here MUST match Citation.index from Section 4
(backend/retrieval/citations.py) — both are 1-indexed in retrieval order,
so [1] in the LLM's answer always points to citations[0] in the response.

Note on history + citations: each turn's history shows the PAST answer text
as the model wrote it (including its own [n] markers from that turn). Those
numbers referred to that turn's sources, not the current turn's. The prompt
makes this explicit so the model doesn't confuse old citation numbers with
the current source list.
"""

from __future__ import annotations
from typing import List, TYPE_CHECKING

from backend.retrieval.fusion import RankedChunk
from backend.retrieval.citations import Citation

if TYPE_CHECKING:
    from backend.memory.models import ConversationTurn


SYSTEM_PROMPT = """You are a precise, grounded assistant that answers questions using ONLY the provided source excerpts.

Rules you must follow:
1. Answer using only information found in the numbered sources below. Do not use outside knowledge.
2. CITATION REQUIREMENT (MANDATORY, NO EXCEPTIONS): every sentence that states a fact must end with a citation marker like [1] before the final period, even if there is only one source and the connection feels obvious. If a sentence draws on multiple sources, cite all of them, like [1][3]. A sentence with a fact and no citation marker is an incomplete answer.
   Example of correct citation style:
     "Aggregators must contribute 1-2% of each transaction to the welfare fund [1]. Workers are entitled to 14 days' notice before deactivation [1]."
   Example of INCORRECT style (do not do this):
     "Aggregators must contribute 1-2% of each transaction to the welfare fund."
3. If the sources only partially answer the question, answer what you can (with citations as above) and clearly state what is missing or uncertain.
4. If the sources do not contain enough information to answer at all, say so directly. Do not guess or fill gaps with outside knowledge.
5. Do not fabricate citation numbers. Only use numbers that correspond to a source actually provided to you.
6. Keep your answer focused and avoid restating the sources verbatim — synthesize in your own words, but never drop the citation marker while doing so.
7. If CONVERSATION HISTORY is provided below, use it only to understand what the user is referring to (e.g. pronouns like "that" or "it"). The citation numbers inside old history turns belong to that earlier turn, not to the current SOURCES list — never reuse them when answering the current question.
"""


def _format_history_block(turns: List["ConversationTurn"]) -> str:
    """
    Format recent conversation turns into a readable block.

    Example output:
        Q: What welfare fund contribution must aggregators make?
        A: Aggregators must contribute 1-2% of each transaction [1].

        Q: What about the notice period?
        A: Workers are entitled to 14 days' written notice [1].
    """
    if not turns:
        return ""

    lines = []
    for turn in turns:
        lines.append(f"Q: {turn.query}\nA: {turn.answer}")
    return "\n\n".join(lines)


def _format_context_block(chunks: List[RankedChunk], citations: List[Citation]) -> str:
    """
    Format retrieved chunks into a numbered context block.

    Example output:
        [1] (gig_workers_act.pdf, Page 3)
        The Rajasthan Platform-Based Gig Workers Act 2023 mandates...

        [2] (mgnrega_report.pdf, Page 7)
        MGNREGA guarantees 100 days of wage employment...
    """
    blocks = []
    for chunk, citation in zip(chunks, citations):
        header = f"[{citation.index}] ({citation.filename}, Page {citation.page_number})"
        blocks.append(f"{header}\n{chunk.text}")
    return "\n\n".join(blocks)


def build_user_prompt(
    query: str,
    chunks: List[RankedChunk],
    citations: List[Citation],
    history: List["ConversationTurn"] | None = None,
) -> str:
    """
    Build the full user message: optional history + numbered sources + question.

    Args:
        query:     The user's current question.
        chunks:    Re-ranked chunks from Retriever.retrieve() (Section 4).
        citations: Matching Citation objects, same order as chunks.
        history:   Recent ConversationTurn objects, oldest first (Section 6.1).
                   None or [] means no history — prompt is unchanged from
                   Section 5 behaviour.

    Returns:
        Formatted string ready to send as the user message to Groq.
    """
    context_block = _format_context_block(chunks, citations)

    history_section = ""
    if history:
        history_block = _format_history_block(history)
        history_section = f"""CONVERSATION HISTORY (for context only — do not cite from this):

{history_block}

"""

    return f"""{history_section}SOURCES:

{context_block}

QUESTION:
{query}

Answer the question using only the sources above. Remember: every factual sentence must end with a [n] citation marker matching the source number — this is required, not optional."""
