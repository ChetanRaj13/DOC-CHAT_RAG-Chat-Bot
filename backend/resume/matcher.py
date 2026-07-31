"""
backend/resume/matcher.py — Job description -> ranked resume matches.

Mirrors the existing document RAG pattern (broad retrieval, then a more
expensive precise step on a shortlist) rather than inventing a new
pattern: cosine similarity narrows a large resume pool down to a
shortlist cheaply, then the LLM — which is slower and costs tokens per
call — only runs on that shortlist, generating a 0-100 relevance score
and a short explanation for each.

Uses backend.embeddings.sentence_transformer.get_embedder() — the same
embedder singleton already used for document chunks — so resume vectors
live in the same embedding space with no separate model to load.
"""

from __future__ import annotations
import json
import math
from typing import List

from backend.core.logging import logger
from backend.embeddings.sentence_transformer import get_embedder
from backend.llm.groq_llm import GroqLLM, GroqLLMError
from backend.memory.resumes import ResumeRegistry

SHORTLIST_SIZE = 10          # how many resumes advance to the LLM scoring step
MAX_RESUME_CHARS_FOR_SCORING = 3000  # keep the per-candidate prompt a reasonable size

SCORING_SYSTEM_PROMPT = """You are a recruiting assistant. Given a job description
and a candidate's resume, score how well the candidate matches on a 0-100 scale
and give a one-sentence reason. Be honest — most candidates are partial matches,
not perfect ones. Respond with ONLY valid JSON, no markdown, no extra text."""

SCORING_USER_PROMPT_TEMPLATE = """Job description:
---
{jd}
---

Candidate resume ({name}):
---
{resume_excerpt}
---

Respond with JSON exactly in this shape:
{{"score": <integer 0-100>, "reason": "<one sentence explaining the score>"}}"""


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _score_candidate(jd: str, resume) -> dict:
    """Returns {"score": int, "reason": str}. Falls back to a neutral
    score with an explanatory reason if the LLM call or JSON parsing fails,
    so one bad candidate doesn't break the whole ranked list."""
    llm = GroqLLM()
    excerpt = resume.raw_text[:MAX_RESUME_CHARS_FOR_SCORING]
    try:
        raw = llm.generate(
            system_prompt=SCORING_SYSTEM_PROMPT,
            user_prompt=SCORING_USER_PROMPT_TEMPLATE.format(
                jd=jd, name=resume.name or resume.filename, resume_excerpt=excerpt
            ),
            temperature=0.1,
            max_tokens=200,
        )
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").lstrip("json").strip()
        parsed = json.loads(cleaned)
        return {
            "score": int(parsed.get("score", 0)),
            "reason": str(parsed.get("reason", "")).strip(),
        }
    except (GroqLLMError, json.JSONDecodeError, ValueError, TypeError) as e:
        logger.warning(f"Scoring failed for resume {resume.resume_id}: {e}")
        return {"score": 0, "reason": "Could not be scored automatically — review manually."}


def match_resumes(job_description: str, user_id: str, top_n: int = 5) -> List[dict]:
    """
    Rank stored resumes against a job description.

    Returns a list of dicts, best match first:
        {
            "resume_id", "name", "filename", "email", "location",
            "skills", "score" (0-100), "reason"
        }
    Empty list if the user has no stored resumes.
    """
    registry = ResumeRegistry()
    resumes = registry.list_resumes(user_id)
    if not resumes:
        return []

    # ── Stage 1: cheap similarity shortlist ─────────────────────────────
    embedder = get_embedder()
    jd_vector = embedder.embed_texts([job_description])[0]

    scored_by_similarity = sorted(
        resumes,
        key=lambda r: _cosine_similarity(jd_vector, r.embedding),
        reverse=True,
    )
    shortlist = scored_by_similarity[:SHORTLIST_SIZE]
    logger.info(
        f"Resume matching: {len(resumes)} total, shortlisted top "
        f"{len(shortlist)} by similarity for LLM scoring"
    )

    # ── Stage 2: precise LLM scoring on the shortlist only ──────────────
    results = []
    for resume in shortlist:
        scoring = _score_candidate(job_description, resume)
        results.append({
            "resume_id": resume.resume_id,
            "name":      resume.name or resume.filename,
            "filename":  resume.filename,
            "email":     resume.email,
            "location":  resume.location,
            "skills":    resume.skills,
            "score":     scoring["score"],
            "reason":    scoring["reason"],
        })

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:top_n]
