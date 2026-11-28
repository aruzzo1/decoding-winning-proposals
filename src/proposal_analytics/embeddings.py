"""Embedding backends and OpenAI credentials.

* ``openai``: ``OpenAIEmbeddings()`` defaults, as in the original (``text-embedding-ada-002``). Needs
  ``OPENAI_API_KEY``, read from the environment or a git-ignored ``.env``; never hard-coded.
* ``local`` (EXTENSION): ``all-MiniLM-L6-v2`` via Chroma's ONNX embedding function; no API key.
* ``hashing`` (tests only): deterministic hashed bag of words.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np
from dotenv import load_dotenv

from proposal_analytics.config import PROJECT_ROOT


class MissingCredentialsError(RuntimeError):
    """Raised when an OpenAI-backed component is used without ``OPENAI_API_KEY``."""


def openai_available() -> bool:
    """True when ``OPENAI_API_KEY`` is set (environment or project ``.env``)."""
    load_dotenv(PROJECT_ROOT / ".env")
    return bool(os.getenv("OPENAI_API_KEY"))


def openai_client():
    """OpenAI client from ``OPENAI_API_KEY`` and optional ``OPENAI_BASE_URL``."""
    if not openai_available():
        raise MissingCredentialsError(
            "OPENAI_API_KEY is not set. Copy .env.example to .env and add a key, or use offline mode."
        )
    from openai import OpenAI

    return OpenAI()


class Embedder(Protocol):
    """Interface shared by the embedding backends."""

    name: str

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts."""
        ...


class OpenAIEmbedder:
    """OpenAI embeddings (original backend), embedded in batches of 32 as the original did."""

    name = "openai"

    def __init__(self, model: str = "text-embedding-ada-002", batch_size: int = 32) -> None:
        self.model, self.batch_size, self._client = model, batch_size, openai_client()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in batches."""
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self._client.embeddings.create(model=self.model, input=texts[i : i + self.batch_size])
            out.extend(d.embedding for d in resp.data)
        return out


class LocalEmbedder:
    """``all-MiniLM-L6-v2`` (ONNX, via Chroma); downloaded once to the user cache."""

    name = "local"

    def __init__(self, batch_size: int = 256) -> None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self.batch_size, self._fn = batch_size, DefaultEmbeddingFunction()

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts in batches."""
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(np.asarray(v, dtype=float).tolist() for v in self._fn(texts[i : i + self.batch_size]))
        return out


class HashingEmbedder:
    """Deterministic, L2-normalised hashed bag-of-words vectors (tests; not semantic)."""

    name = "hashing"
    _token = re.compile(r"[a-z0-9]+")

    def __init__(self, dimensions: int = 256) -> None:
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts."""
        vectors = []
        for text in texts:
            v = np.zeros(self.dimensions)
            for tok in self._token.findall(text.lower()):
                v[
                    int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little") % self.dimensions
                ] += 1
            n = np.linalg.norm(v)
            vectors.append((v / n if n else v).tolist())
        return vectors


def get_embedder(name: str, openai_model: str = "text-embedding-ada-002") -> Embedder:
    """Create an embedder by name: ``openai``, ``local`` or ``hashing``."""
    if name == "openai":
        return OpenAIEmbedder(openai_model)
    if name == "local":
        return LocalEmbedder()
    if name == "hashing":
        return HashingEmbedder()
    raise ValueError(f"Unknown embedder {name!r}")
