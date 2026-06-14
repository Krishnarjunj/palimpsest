"""Embedding backends behind one interface, with the prefix discipline baked in.

The store reads :data:`EMBED_DIM` at schema-creation time. ``assert_compatible`` is a HARD error on
dimensionality mismatch — silently mixing vector spaces corrupts retrieval with no exception
otherwise. The ``search_document:`` / ``search_query:`` prefixes are applied here, never at call
sites (the nomic prefix trap).

Heavy backends (Ollama HTTP, sentence-transformers) import their dependencies lazily so this module —
and therefore the deterministic core that imports the :class:`~palimpsest.ports.Embedder` protocol —
stays importable with only the core dependencies installed.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np

from .ports import Vector

#: Default embedding dimensionality (nomic-embed-text). The store's ``vec0`` table is ``FLOAT[dim]``.
EMBED_DIM = 768

_NOMIC_DOC_PREFIX = "search_document: "
_NOMIC_QUERY_PREFIX = "search_query: "
_WORD_RE = re.compile(r"[a-z0-9]+")


class EmbeddingDimMismatch(ValueError):
    """Raised when a backend's dim disagrees with the store's vector width."""


def assert_compatible(backend_dim: int, store_dim: int) -> None:
    """Hard-fail if a backend and a store disagree on vector width."""
    if backend_dim != store_dim:
        raise EmbeddingDimMismatch(
            f"embedder dim {backend_dim} != store dim {store_dim}; refusing to mix vector spaces"
        )


class NomicOllamaBackend:
    """Default backend: nomic-embed-text (768) served by Ollama. Lazily imports ``ollama``."""

    name = "nomic-embed-text"

    def __init__(self, model: str = "nomic-embed-text", host: str | None = None) -> None:
        self._model = model
        self._host = host

    @property
    def dim(self) -> int:
        return EMBED_DIM

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:  # pragma: no cover - needs Ollama
        return [self._embed(_NOMIC_DOC_PREFIX + t) for t in texts]

    def embed_query(self, text: str) -> Vector:  # pragma: no cover - needs Ollama
        return self._embed(_NOMIC_QUERY_PREFIX + text)

    def _embed(self, text: str) -> Vector:  # pragma: no cover - needs Ollama
        """One embed call, with the nomic prefix already applied. The prefix discipline lives here, not
        at call sites — omitting it silently degrades retrieval with no error."""
        import ollama

        client = ollama.Client(host=self._host) if self._host else ollama
        return client.embed(model=self._model, input=text)["embeddings"][0]


class BGESentenceTransformerBackend:
    """Configurable fallback: bge-small-en-v1.5 (384) via sentence-transformers. Lazily imports torch."""

    name = "bge-small-en-v1.5"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        self._model = model
        self._encoder_obj = None

    @property
    def dim(self) -> int:
        return 384

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:  # pragma: no cover - needs torch
        return [vec.tolist() for vec in self._encoder().encode(list(texts), normalize_embeddings=True)]

    def embed_query(self, text: str) -> Vector:  # pragma: no cover - needs torch
        return self._encoder().encode([text], normalize_embeddings=True)[0].tolist()

    def _encoder(self):  # pragma: no cover - needs torch
        if self._encoder_obj is None:
            from sentence_transformers import SentenceTransformer

            self._encoder_obj = SentenceTransformer(self._model)
        return self._encoder_obj


class HashingBowBackend:
    """A dependency-free hashing bag-of-words embedder.

    Tokens are hashed into a fixed-width vector (a hashing vectorizer) and the result is L2-normalized,
    so cosine similarity tracks lexical overlap. It loads no weights and makes no network calls, which
    makes it the embedder for the **fully-offline benchmark run** and for deterministic tests — a
    legitimately weak RAG baseline that Palimpsest must beat. The ``search_document:`` /
    ``search_query:`` prefixes are intentionally *not* applied (they would only add shared noise tokens
    to every vector)."""

    name = "hashing-bow"

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self._dim, dtype=np.float32)
        for tok in _WORD_RE.findall(text.lower()):
            bucket = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest(), "little")
            v[bucket % self._dim] += 1.0
        norm = float(np.linalg.norm(v)) or 1.0
        return v / norm

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self._vec(text)


__all__ = [
    "EMBED_DIM",
    "EmbeddingDimMismatch",
    "assert_compatible",
    "NomicOllamaBackend",
    "BGESentenceTransformerBackend",
    "HashingBowBackend",
]
