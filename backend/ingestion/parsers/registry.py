# backend/ingestion/parsers/registry.py

from pathlib import Path
from backend.ingestion.parsers.base import BaseParser
from backend.ingestion.parsers.pdf import PDFParser
from backend.ingestion.parsers.docx import DOCXParser


# ── Add new formats here only ──────────────────────────────────────────
PARSER_REGISTRY: dict[str, BaseParser] = {
    ".pdf":  PDFParser(),
    ".docx": DOCXParser(),
    # ".pptx": PPTXParser(),   ← future
    # ".txt":  TXTParser(),    ← future
    # ".md":   MarkdownParser(),
    # ".xlsx": ExcelParser(),
}
# ───────────────────────────────────────────────────────────────────────

SUPPORTED_EXTENSIONS = list(PARSER_REGISTRY.keys())


def get_parser(filename: str) -> BaseParser:
    ext = Path(filename).suffix.lower()
    parser = PARSER_REGISTRY.get(ext)
    if not parser:
        raise ValueError(
            f"Unsupported file type '{ext}'. "
            f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    return parser