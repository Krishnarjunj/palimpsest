"""The baselines every run must beat, plus the Palimpsest provider.

All implement ``harness.MemoryProvider``; the claim is *lift* over these on one shared harness:
* ``NoMemoryProvider``   — empty context (the floor).
* ``NaiveRagProvider``   — embed-and-retrieve top-k chunks, no reconciliation (Phase 1).
* ``FullContextProvider``— stuff the whole conversation (fits LongMemEval_S; N/A on _M — itself a result).
* ``PalimpsestProvider`` — the conflict-aware store (Phase 2).
"""

from __future__ import annotations


class NoMemoryProvider:
    name = "no-memory"

    def reset(self) -> None:
        raise NotImplementedError

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        raise NotImplementedError

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        raise NotImplementedError


class NaiveRagProvider:
    """Embed every utterance, retrieve top-k by similarity, concatenate. No conflict handling."""

    name = "naive-rag"

    def __init__(self, embedder: object | None = None, dim: int | None = None) -> None:
        self._embedder = embedder
        self._dim = dim

    def reset(self) -> None:
        raise NotImplementedError

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        raise NotImplementedError

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        raise NotImplementedError


class FullContextProvider:
    name = "full-context"

    def reset(self) -> None:
        raise NotImplementedError

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        raise NotImplementedError

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        raise NotImplementedError


class PalimpsestProvider:
    name = "palimpsest"

    def __init__(self, store: object | None = None, embedder: object | None = None) -> None:
        self._store = store
        self._embedder = embedder

    def reset(self) -> None:
        raise NotImplementedError

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        raise NotImplementedError

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        raise NotImplementedError


__all__ = ["NoMemoryProvider", "NaiveRagProvider", "FullContextProvider", "PalimpsestProvider"]
