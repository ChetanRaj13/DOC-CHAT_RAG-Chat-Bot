# backend/ingestion/parsers/pdf.py
#
# Bug fix: the original code called doc.close() then immediately tried
# len(doc) on the closed document (raises "document closed" in this
# PyMuPDF version), followed by a correct workaround that reopened the
# file as doc2 just to get the count — but the broken line above it ran
# first and crashed before the workaround could execute.
#
# Fix: capture page_count BEFORE closing doc. No second file open needed.

import fitz  # PyMuPDF
from backend.ingestion.parsers.base import BaseParser, ParsedDocument
from backend.core.logging import logger


class PDFParser(BaseParser):
    MIN_TEXT_LENGTH = 50  # below this -> likely scanned

    def supports(self, file_extension: str) -> bool:
        return file_extension.lower() == ".pdf"

    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as e:
            raise ValueError(f"Could not open PDF '{filename}': {e}")

        total_pages = len(doc)  # captured BEFORE closing — this is the only count we need

        pages_text = []
        scanned_pages = 0
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if len(text.strip()) < self.MIN_TEXT_LENGTH:
                scanned_pages += 1
                logger.warning(
                    f"{filename} page {page_num} appears scanned (no text layer)"
                )
            else:
                pages_text.append(text)

        doc.close()

        # If ALL pages are scanned, raise clear error
        if scanned_pages == total_pages:
            raise ValueError(
                f"'{filename}' appears to be a scanned PDF with no text layer. "
                f"Please upload a text-based PDF or convert it using OCR first."
            )

        # If SOME pages are scanned, warn but continue
        if scanned_pages > 0:
            logger.warning(
                f"{filename}: {scanned_pages}/{total_pages} pages are scanned "
                f"and will be skipped."
            )

        full_text = "\n\n".join(pages_text)

        return ParsedDocument(
            text=full_text,
            page_count=total_pages,
            metadata={"scanned_pages": scanned_pages},
        )
