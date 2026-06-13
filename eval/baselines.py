"""The baselines every run must beat, plus the Palimpsest provider.

All implement ``harness.MemoryProvider``; the claim is *lift* over these on one shared harness:
* ``NoMemoryProvider``   — empty context (the floor).
* ``NaiveRagProvider``   — embed every utterance, retrieve top-k by similarity, no reconciliation.
* ``FullContextProvider``— stuff the whole conversation (fits LongMemEval_S; N/A on _M — a result).
* ``PalimpsestProvider`` — the conflict-aware store (Phase 2).
"""

from __future__ import annotations

from palimpsest.embed import EMBED_DIM
from palimpsest.ports import Embedder, Fact
from palimpsest.store import Store


class NoMemoryProvider:
    """The floor: no memory at all. Every answer must come from the question alone."""

    name = "no-memory"

    def reset(self) -> None:
        pass

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        pass

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        return "", []


class FullContextProvider:
    """Concatenate the entire conversation into the context (the upper-bound on recall, worst on cost)."""

    name = "full-context"

    def __init__(self) -> None:
        self._lines: list[str] = []

    def reset(self) -> None:
        self._lines = []

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        self._lines.append(text)

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        return "\n".join(self._lines), list(range(len(self._lines)))


class NaiveRagProvider:
    """Embed every utterance, retrieve top-k by similarity, concatenate. No conflict handling — the
    classic RAG memory baseline. Backed by an in-memory :class:`~palimpsest.store.Store` on the numpy
    path, reusing the tested KNN primitive."""

    name = "naive-rag"

    def __init__(self, embedder: Embedder, dim: int | None = None) -> None:
        self._embedder = embedder
        self._dim = dim or getattr(embedder, "dim", EMBED_DIM)
        self._store: Store | None = None
        self._n = 0
        self.reset()

    def reset(self) -> None:
        if self._store is not None:
            self._store.close()
        self._store = Store(":memory:", dim=self._dim, vec_enabled=False)
        self._n = 0

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        assert self._store is not None
        ts = self._n if occurred_at is None else occurred_at
        emb = self._embedder.embed_documents([text])[0]
        self._store.add_fact(
            Fact(entity_id="conversation", attribute="utterance", valid_from=ts, recorded_at=ts,
                 value=text, source=source),
            embedding=emb,
        )
        self._n += 1

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        assert self._store is not None
        q = self._embedder.embed_query(query)
        hits = self._store.search(q, limit=k, as_of_valid=as_of)
        block = "\n".join(h.fact.value or "" for h in hits)
        return block, [h.fact.id for h in hits if h.fact.id is not None]


class PalimpsestProvider:
    """The conflict-aware store as a provider (Phase 2)."""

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
