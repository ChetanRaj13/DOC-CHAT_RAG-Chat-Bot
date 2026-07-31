# backend/ingestion/cleaner.py

import re
import unicodedata


def clean_text(text: str) -> str:
    # Normalize unicode (handles smart quotes, em-dashes, etc.)
    text = unicodedata.normalize("NFKC", text)

    # Remove null bytes and control characters (except newlines/tabs)
    text = re.sub(r"[\x00-\x08\x0b-\x0c\x0e-\x1f\x7f]", "", text)

    # Collapse 3+ newlines into 2 (preserve paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse multiple spaces into one
    text = re.sub(r"[ \t]{2,}", " ", text)

    # Remove lines that are just page numbers or headers (e.g. "- 3 -", "Page 3")
    text = re.sub(r"(?m)^\s*(page\s+\d+|\-\s*\d+\s*\-)\s*$", "", text, flags=re.IGNORECASE)

    return text.strip()


def is_meaningful(text: str, min_length: int = 50) -> bool:
    """Filter out chunks that are too short to be useful."""
    return len(text.strip()) >= min_length