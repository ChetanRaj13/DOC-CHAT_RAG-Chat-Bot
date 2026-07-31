# backend/ingestion/parsers/base.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class ParsedDocument:
    text:       str
    page_count: Optional[int]
    metadata:   dict          # any extra info the parser can extract


class BaseParser(ABC):

    @abstractmethod
    def parse(self, file_bytes: bytes, filename: str) -> ParsedDocument:
        """
        Parse raw file bytes into text + metadata.
        Must raise ValueError with a user-friendly message on failure.
        """
        pass

    @abstractmethod
    def supports(self, file_extension: str) -> bool:
        pass