"""
backend/resume/extractor.py — Structured field extraction from resume text.

Regex/rule-based extraction is reliable for email and phone (well-defined
patterns) but not for name, education, experience, or skills — those vary
too much in format across resumes. This module uses the LLM for the fields
that genuinely need language understanding, and regex only as a fallback
safety net for email/phone in case the LLM misses them.

Reuses the existing GroqLLM class (backend/llm/groq_llm.py) — no new LLM
client or API key handling needed.
"""

from __future__ import annotations
import json
import re

from backend.core.logging import logger
from backend.llm.groq_llm import GroqLLM, GroqLLMError

EMAIL_PATTERN = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
PHONE_PATTERN = re.compile(r"(\+?\d{1,3}[-.\s]?)?\(?\d{3,4}\)?[-.\s]?\d{3,4}[-.\s]?\d{3,4}")

EXTRACTION_SYSTEM_PROMPT = """You extract structured information from resumes.
Respond with ONLY a valid JSON object — no markdown formatting, no code fences,
no explanation text before or after. If a field isn't present in the resume,
use an empty string "" or empty list [] as appropriate. Never invent information
that isn't in the text."""

EXTRACTION_USER_PROMPT_TEMPLATE = """Extract the following fields from this resume as JSON:

{{
  "name": "full name of the candidate",
  "email": "email address",
  "phone": "phone number",
  "location": "city, state/country",
  "linkedin": "LinkedIn profile URL if present",
  "education": [
    {{"degree": "...", "institution": "...", "year": "..."}}
  ],
  "experience": [
    {{"title": "...", "company": "...", "duration": "...", "summary": "one-line summary"}}
  ],
  "skills": ["skill1", "skill2", "..."]
}}

Resume text:
---
{resume_text}
---

JSON:"""


def _regex_fallback(field: str, text: str) -> str:
    """Used only if the LLM's extraction left email/phone empty."""
    if field == "email":
        m = EMAIL_PATTERN.search(text)
        return m.group(0) if m else ""
    if field == "phone":
        m = PHONE_PATTERN.search(text)
        return m.group(0).strip() if m else ""
    return ""


def _strip_code_fences(text: str) -> str:
    """
    LLMs sometimes wrap JSON in ```json ... ``` even when told not to.
    Strip that before parsing rather than failing on it.
    """
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_resume_fields(resume_text: str) -> dict:
    """
    Extract structured fields from raw resume text using the LLM.

    Returns a dict with keys: name, email, phone, location, linkedin,
    education (list[dict]), experience (list[dict]), skills (list[str]).

    Never raises — on any failure (LLM error, bad JSON), returns a dict
    with empty/default values and logs the failure, so one bad resume
    doesn't block the rest of an upload batch.
    """
    llm = GroqLLM()
    truncated_text = resume_text[:8000]  # keep the extraction prompt a reasonable size

    try:
        raw_response = llm.generate(
            system_prompt=EXTRACTION_SYSTEM_PROMPT,
            user_prompt=EXTRACTION_USER_PROMPT_TEMPLATE.format(resume_text=truncated_text),
            temperature=0.0,   # deterministic extraction, not creative generation
            max_tokens=1500,
        )
    except GroqLLMError as e:
        logger.error(f"Resume field extraction failed (LLM call): {e}")
        return _empty_fields()

    cleaned = _strip_code_fences(raw_response)
    try:
        fields = json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.error(f"Resume field extraction failed (invalid JSON from LLM): {e}. Raw: {cleaned[:200]!r}")
        return _empty_fields()

    # Normalise + fallback for the two fields regex can reliably catch
    fields.setdefault("name", "")
    fields.setdefault("email", "") or fields.update(email=_regex_fallback("email", resume_text))
    fields.setdefault("phone", "") or fields.update(phone=_regex_fallback("phone", resume_text))
    fields.setdefault("location", "")
    fields.setdefault("linkedin", "")
    fields.setdefault("education", [])
    fields.setdefault("experience", [])
    fields.setdefault("skills", [])

    if not fields.get("email"):
        fields["email"] = _regex_fallback("email", resume_text)
    if not fields.get("phone"):
        fields["phone"] = _regex_fallback("phone", resume_text)

    return fields


def _empty_fields() -> dict:
    return {
        "name": "", "email": "", "phone": "", "location": "", "linkedin": "",
        "education": [], "experience": [], "skills": [],
    }
