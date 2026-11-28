r"""Chunking with LangChain's ``CharacterTextSplitter(chunk_size=500, chunk_overlap=100)``, page by page.

Reproduction note: ``CharacterTextSplitter`` splits only on its separator (``"\n\n"``). Text extracted by pypdf
contains single newlines, so each page normally becomes one chunk regardless of ``chunk_size``. The original's
"500-character chunks" were therefore effectively page-level chunks (1,355 chunks from 1,527 proposal pages). The
behaviour is reproduced, not changed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_text_splitters import CharacterTextSplitter

# The splitter logs a warning for every chunk longer than chunk_size, i.e. for almost every page.
logging.getLogger("langchain_text_splitters.base").setLevel(logging.ERROR)


@dataclass(frozen=True)
class Chunk:
    """A text chunk with provenance (anonymous document ID and 1-based page)."""

    chunk_id: str
    doc_id: str
    page: int
    text: str


def chunk_pages(doc_id: str, pages: list[str], chunk_size: int = 500, chunk_overlap: int = 100) -> list[Chunk]:
    """Split each page independently, as ``split_documents`` did on PyPDFLoader's per-page documents."""
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for page_number, text in enumerate(pages, start=1):
        for n, piece in enumerate(splitter.split_text(text)):
            chunks.append(Chunk(f"{doc_id}:p{page_number}:c{n}", doc_id, page_number, piece))
    return chunks
