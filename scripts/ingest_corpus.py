"""Ingest a proposal corpus: extract text, chunk, and build the RFP retrieval index.

    python scripts/ingest_corpus.py                 # private corpus in data/private/ (see data/README.md)
    python scripts/ingest_corpus.py --synthetic     # SYNTHETIC DEMONSTRATION DATA
    python scripts/ingest_corpus.py --embedder openai

Prints aggregate counts only (no document names).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections import Counter

from proposal_analytics.config import (
    PRIVATE_INDEX_DIR,
    PRIVATE_PROPOSALS_DIR,
    PRIVATE_RFP_DIR,
    SYNTHETIC_DIR,
    Settings,
)
from proposal_analytics.document_loader import discover_documents
from proposal_analytics.embeddings import get_embedder
from proposal_analytics.pipeline import index_corpus
from proposal_analytics.synthetic import make_synthetic_corpus

logger = logging.getLogger("ingest")


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--embedder", choices=["local", "openai", "hashing"], default="local")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    settings = Settings()
    if args.synthetic:
        proposal_paths, rfp, _ = make_synthetic_corpus(SYNTHETIC_DIR)
        folder, rfp_paths, persist = proposal_paths[0].parent, [rfp], None
    else:
        folder, rfp_paths, persist = PRIVATE_PROPOSALS_DIR, sorted(PRIVATE_RFP_DIR.glob("*.pdf")), PRIVATE_INDEX_DIR
    try:
        docs = discover_documents(folder)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    corpus = index_corpus(docs, rfp_paths, get_embedder(args.embedder, settings.embedding_model), settings, persist)
    scanned = sum(d.text_page_fraction < settings.min_text_fraction for d in corpus.documents.values())
    logger.info(
        "Documents %s | pages %d | chunks %d | RFP files %d, chunks %d | mostly scanned: %d",
        dict(Counter(d.kind for d in docs)),
        sum(len(d.pages) for d in corpus.documents.values()),
        sum(len(c) for c in corpus.chunks.values()),
        len(rfp_paths),
        len(corpus.rfp_chunks),
        scanned,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
