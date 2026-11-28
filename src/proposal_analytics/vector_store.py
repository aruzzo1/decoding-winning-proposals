"""Chroma collections for proposal and RFP chunks (the original's ``chroma_props_db`` and ``chroma_rfp_db``).

LangChain's Chroma wrapper used Chroma's default distance, squared L2; it is kept here.
"""

from __future__ import annotations

from pathlib import Path

import chromadb

from proposal_analytics.chunking import Chunk


class ChunkStore:
    """A Chroma collection of chunks; ``persist_dir=None`` keeps it in memory (tests, synthetic demo)."""

    def __init__(self, name: str, embedder_name: str, persist_dir: Path | None = None) -> None:
        if persist_dir is None:
            self._client = chromadb.EphemeralClient()
        else:
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir))
        self.name = f"{name}_{embedder_name}"
        self.embedder_name = embedder_name
        self._collection = self._open()

    def _open(self):
        col = self._client.get_or_create_collection(
            self.name,
            configuration={"hnsw": {"space": "l2"}},
            metadata={"embedder": self.embedder_name},
            embedding_function=None,
        )
        if (col.metadata or {}).get("embedder") != self.embedder_name:
            raise RuntimeError(f"Collection {self.name!r} was built with a different embedder")
        return col

    def reset(self) -> None:
        """Delete and recreate the collection."""
        self._client.delete_collection(self.name)
        self._collection = self._open()

    def count(self) -> int:
        """Number of stored chunks."""
        return self._collection.count()

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        """Store chunks and vectors (batched below Chroma's limit)."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors differ in length")
        step = max(1, self._client.get_max_batch_size() - 1)
        for i in range(0, len(chunks), step):
            part = chunks[i : i + step]
            self._collection.add(
                ids=[c.chunk_id for c in part],
                embeddings=vectors[i : i + step],
                documents=[c.text for c in part],
                metadatas=[{"doc_id": c.doc_id, "page": c.page} for c in part],
            )

    def query(self, vector: list[float], k: int) -> list[tuple[Chunk, float]]:
        """The ``k`` nearest chunks with squared-L2 distances, closest first."""
        n = min(k, self.count())
        if n == 0:
            return []
        r = self._collection.query(
            query_embeddings=[vector], n_results=n, include=["documents", "metadatas", "distances"]
        )
        return [
            (Chunk(cid, str(m["doc_id"]), int(m["page"]), doc), float(d))
            for cid, doc, m, d in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0], strict=True)
        ]
