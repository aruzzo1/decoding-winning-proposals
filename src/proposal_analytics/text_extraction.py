"""PDF text extraction with pypdf (the engine behind LangChain's ``PyPDFLoader``, which the original used)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logging.getLogger("pypdf").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

#: A page with fewer extracted characters than this is treated as having no text layer (scanned image).
EMPTY_PAGE_CHARS = 50


class ExtractionError(RuntimeError):
    """Raised when a PDF cannot be read."""


@dataclass(frozen=True)
class ExtractedDocument:
    """Per-page text of one PDF."""

    name: str
    pages: list[str]

    @property
    def full_text(self) -> str:
        """Pages joined with newlines, as the original did."""
        return "\n".join(self.pages)

    @property
    def text_page_fraction(self) -> float:
        """Share of pages with a usable text layer; low values indicate scanned documents."""
        if not self.pages:
            return 0.0
        return sum(len(p.strip()) >= EMPTY_PAGE_CHARS for p in self.pages) / len(self.pages)

    def truncated(self, limit: int) -> str:
        """First ``limit`` characters of the full text (the original sent 10,000 to the extraction prompt)."""
        return self.full_text[:limit]


def extract_pdf(path: Path) -> ExtractedDocument:
    """Extract the text of every page.

    Raises
    ------
    ExtractionError
        If the file is missing or not a readable PDF.
    """
    if not path.is_file():
        raise ExtractionError(f"File not found: {path}")
    try:
        reader = PdfReader(path)
        return ExtractedDocument(path.name, [page.extract_text() or "" for page in reader.pages])
    except (PdfReadError, OSError, ValueError, KeyError) as exc:
        raise ExtractionError(f"Could not read {path.name}: {exc}") from exc


def extract_many(paths: list[Path]) -> dict[Path, ExtractedDocument]:
    """Extract several PDFs, skipping (and logging) unreadable files."""
    result = {}
    for path in paths:
        try:
            result[path] = extract_pdf(path)
        except ExtractionError as exc:
            logger.warning("Skipping: %s", exc)
    return result
