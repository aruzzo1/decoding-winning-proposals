"""Retrieval of RFP evaluation criteria.

The original retrieved criteria with one fixed query, ``"What are the RFP's evaluation criteria?"`` (k=5), inside
the scoring loop. Because the query never changed, every proposal was scored against the same five RFP chunks.
:func:`retrieve_criteria` reproduces this; it is called once and reused.

The proposal collection (``chroma_props_db``) was built but never queried by the original; proposal analysis read
the first 10,000 characters of each PDF directly.
"""

from __future__ import annotations

from proposal_analytics.chunking import Chunk
from proposal_analytics.embeddings import Embedder
from proposal_analytics.vector_store import ChunkStore


def retrieve(store: ChunkStore, embedder: Embedder, query: str, k: int) -> list[tuple[Chunk, float]]:
    """Embed ``query`` and return the ``k`` nearest chunks with distances."""
    if not query.strip():
        raise ValueError("Query is empty")
    return store.query(embedder.embed([query])[0], k)


def retrieve_criteria(store: ChunkStore, embedder: Embedder, query: str, k: int = 5) -> str:
    """RFP criteria context: the retrieved chunks' text joined with newlines, as in the original."""
    return "\n".join(chunk.text for chunk, _ in retrieve(store, embedder, query, k))
