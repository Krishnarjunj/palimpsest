"""The baselines every run must beat, plus the Palimpsest provider.

All implement ``harness.MemoryProvider``; the claim is *lift* over these on one shared harness:
* ``NoMemoryProvider``   — empty context (the floor).
* ``NaiveRagProvider``   — embed every utterance, retrieve top-k by similarity, no reconciliation.
* ``FullContextProvider``— stuff the whole conversation (fits LongMemEval_S; N/A on _M — a result).
* ``PalimpsestProvider`` — the conflict-aware store (Phase 2).
"""

from __future__ import annotations

from collections.abc import Callable

from palimpsest import conflict
from palimpsest.conflict import PolicyConfig
from palimpsest.embed import EMBED_DIM
from palimpsest.extract import to_candidates
from palimpsest.ports import Classifier, Embedder, Fact, FactDraft
from palimpsest.recall import recall
from palimpsest.store import Store


class NoMemoryProvider:
    """The floor: no memory at all. Every answer must come from the question alone."""

    name = "no-memory"

    def reset(self) -> None:
        pass

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        pass

    def ingest_batch(self, turns: list[tuple[str, int | None, str | None]]) -> None:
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

    def ingest_batch(self, turns: list[tuple[str, int | None, str | None]]) -> None:
        self._lines.extend(text for text, _occurred_at, _source in turns)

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

    def ingest_batch(self, turns: list[tuple[str, int | None, str | None]]) -> None:
        # No conflict handling to amortize — naive-rag indexes every utterance, so a batch is just a loop.
        for text, occurred_at, source in turns:
            self.ingest(text, occurred_at=occurred_at, source=source)

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        assert self._store is not None
        q = self._embedder.embed_query(query)
        hits = self._store.search(q, limit=k, as_of_valid=as_of)
        block = "\n".join(h.fact.value or "" for h in hits)
        return block, [h.fact.id for h in hits if h.fact.id is not None]


class _FixedClock:
    """Clock pinned to a chosen epoch-ms. Recall recency is anchored to the conversation's *present*
    (the latest ingested world-time), not wall-clock, so dataset facts from years ago are not decayed
    straight into abstention by today's query time."""

    __slots__ = ("_t",)

    def __init__(self, t: int) -> None:
        self._t = t

    def now_ms(self) -> int:
        return self._t


class _AdvancingClock:
    """Monotonic system clock for the write path, so each reconciled version gets a distinct
    ``recorded_at`` (the bitemporal system axis stays strictly ordered)."""

    __slots__ = ("_t", "_step")

    def __init__(self, base: int = 1_000_000_000_000, step: int = 1000) -> None:
        self._t = base
        self._step = step

    def now_ms(self) -> int:
        return self._t

    def advance(self) -> None:
        self._t += self._step


def _render_fact(fact: Fact) -> str:
    """A natural one-line rendering of a reconciled fact for the answerer's context block."""
    attr = fact.attribute.replace("_", " ")
    value = fact.value if fact.value is not None else fact.value_num
    return f"{fact.entity_id} {attr} {value}".strip()


class PalimpsestProvider:
    """The conflict-aware store as a benchmark provider — the Phase-2 differentiator.

    Two things separate it from ``naive-rag``: writes are *reconciled* (extract → ``conflict.ingest``),
    so a knowledge-update **supersedes** its stale predecessor instead of leaving two contradictory
    chunks in the index; and ``context`` **abstains** (an empty block) when recall falls below threshold
    rather than handing the answerer a low-confidence guess to confabulate from.

    Extraction is the one Ollama-gated seam: inject ``extractor`` (``text -> list[FactDraft]``).
    Production wires ``palimpsest.extract.extract`` (local LLM); tests and any fully-offline run inject
    a deterministic extractor. The NLI ``classifier`` is injected the same way (DeBERTa in production,
    scripted offline), which keeps the provider runnable and testable with no weights present."""

    name = "palimpsest"

    def __init__(
        self,
        *,
        embedder: Embedder,
        classifier: Classifier,
        extractor: Callable[[str], list[FactDraft]],
        dim: int | None = None,
        policy: PolicyConfig | None = None,
    ) -> None:
        self._embedder = embedder
        self._classifier = classifier
        self._extractor = extractor
        self._policy = policy or PolicyConfig()
        self._dim = dim or getattr(embedder, "dim", EMBED_DIM)
        self._store: Store | None = None
        self._sysclock = _AdvancingClock()
        self._anchor = 0
        self.reset()

    def reset(self) -> None:
        if self._store is not None:
            self._store.close()
        self._store = Store(":memory:", dim=self._dim, vec_enabled=False)
        self._sysclock = _AdvancingClock()
        self._anchor = 0

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        assert self._store is not None
        drafts = self._extractor(text)
        if not drafts:
            return
        for draft in drafts:
            if occurred_at is not None and draft.occurred_at is None:
                draft.occurred_at = occurred_at
            if source is not None and draft.source is None:
                draft.source = source
        if occurred_at is not None:
            self._anchor = max(self._anchor, occurred_at)
        candidates = to_candidates(drafts, self._embedder)
        conflict.ingest(
            self._store, candidates, classifier=self._classifier, clock=self._sysclock, policy=self._policy
        )
        self._sysclock.advance()

    def ingest_batch(self, turns: list[tuple[str, int | None, str | None]]) -> None:
        """Extract a whole group of turns in *one* LLM call, then reconcile once. This is the cost lever
        that makes a long-haystack benchmark tractable: a session of N turns becomes a single extraction +
        a single ``conflict.ingest`` instead of N of each (per-turn 8B extraction over a 491-turn haystack
        is ~17 h/question). Turns are joined into a speaker-tagged transcript so the model can attribute
        facts; per-turn timestamps collapse to the group's latest ``occurred_at`` — fine, because the
        knowledge-updates the benchmark scores span *sessions* (days apart), and each session is its own
        group. Use :meth:`ingest` when you need per-utterance temporal granularity."""
        assert self._store is not None
        if not turns:
            return
        latest = max((oa for _text, oa, _src in turns if oa is not None), default=None)
        if latest is not None:
            self._anchor = max(self._anchor, latest)  # advance recall's "present" even if nothing extracts
        block = "\n".join(f"{src}: {text}" if src else text for text, _oa, src in turns)
        drafts = self._extractor(block)
        if not drafts:
            return
        for draft in drafts:
            if latest is not None and draft.occurred_at is None:
                draft.occurred_at = latest
        candidates = to_candidates(drafts, self._embedder)
        conflict.ingest(
            self._store, candidates, classifier=self._classifier, clock=self._sysclock, policy=self._policy
        )
        self._sysclock.advance()

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        assert self._store is not None
        anchor = as_of if as_of is not None else (self._anchor or self._sysclock.now_ms())
        result = recall(self._store, self._embedder, query, as_of=as_of, k=k, clock=_FixedClock(anchor))
        if not result.is_known:
            return "", []  # abstain rather than confabulate
        lines: list[str] = []
        ids: list[int] = []
        for scored in result.scored:
            lines.append(_render_fact(scored.fact))
            if scored.fact.id is not None:
                ids.append(scored.fact.id)
        return "\n".join(lines), ids


__all__ = ["NoMemoryProvider", "NaiveRagProvider", "FullContextProvider", "PalimpsestProvider"]
