# backend/ingestion/parsers/docx.py

from docx import Document
from docx.oxml.ns import qn
import io
from backend.ingestion.parsers.base import BaseParser, ParsedDocument
from backend.core.logging import logger


class DOCXParser(BaseParser):

    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() == ".docx"

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        try:
            doc = Document(io.BytesIO(file_bytes))
        except Exception as e:
            raise ValueError(f"Could not open DOCX '{filename}': {e}")

        parts = []

        # Extract paragraphs
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)

        # Extract tables (convert to readable text)
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells
                    if cell.text.strip()
                )
                if row_text:
                    parts.append(row_text)

        if not parts:
            raise ValueError(
                f"'{filename}' appears to be empty or contains no extractable text."
            )

        full_text = "\n\n".join(parts)
        logger.info(f"DOCX parsed: {filename} — {len(parts)} blocks extracted")

        return ParsedDocument(
            text=full_text,
            page_count=None,  # DOCX doesn't have reliable page count
            metadata={},
        )