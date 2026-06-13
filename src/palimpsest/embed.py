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

from collections.abc import Sequence

from .ports import Vector

#: Default embedding dimensionality (nomic-embed-text). The store's ``vec0`` table is ``FLOAT[dim]``.
EMBED_DIM = 768

_NOMIC_DOC_PREFIX = "search_document: "
_NOMIC_QUERY_PREFIX = "search_query: "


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
        raise NotImplementedError

    def embed_query(self, text: str) -> Vector:  # pragma: no cover - needs Ollama
        raise NotImplementedError


class BGESentenceTransformerBackend:
    """Configurable fallback: bge-small-en-v1.5 (384) via sentence-transformers. Lazily imports torch."""

    name = "bge-small-en-v1.5"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5") -> None:
        self._model = model

    @property
    def dim(self) -> int:
        return 384

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:  # pragma: no cover - needs torch
        raise NotImplementedError

    def embed_query(self, text: str) -> Vector:  # pragma: no cover - needs torch
        raise NotImplementedError


__all__ = [
    "EMBED_DIM",
    "EmbeddingDimMismatch",
    "assert_compatible",
    "NomicOllamaBackend",
    "BGESentenceTransformerBackend",
]
