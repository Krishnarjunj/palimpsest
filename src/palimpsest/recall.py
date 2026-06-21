"""The read path: retrieve, rank, and abstain.

``recall`` embeds the query, over-fetches active candidates from the store, ranks them by a composite
of semantic similarity, recency decay, and confidence, and — crucially — returns ``status="unknown"``
when the best candidate is too weak, rather than confabulating.

``composite_score`` is pure and unit-tested directly; ``recall`` is deterministic given an injected
:class:`~palimpsest.ports.Clock` and a deterministic embedder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .ports import Clock, Embedder, Fact, ScoredFact
from .store import Store

#: Recency decay constant: facts lose relevance with a ~180-day half-life.
DEFAULT_HALF_LIFE_DAYS = 180.0
DEFAULT_ABSTAIN_THRESHOLD = 0.45
_MS_PER_DAY = 86_400_000


@dataclass(frozen=True, slots=True)
class RecallConfig:
    k: int = 5
    overfetch: int = 4
    abstain_threshold: float = DEFAULT_ABSTAIN_THRESHOLD
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS


_DEFAULT_RECALL_CONFIG = RecallConfig()


@dataclass(slots=True)
class RecallResult:
    """Outcome of a recall. ``status`` is ``"ok"`` or ``"unknown"`` (abstention). ``scored`` is the
    ranked top-k either way, so an abstention is still inspectable."""

    status: str
    query: str
    scored: list[ScoredFact] = field(default_factory=list)

    @property
    def top(self) -> Fact | None:
        return self.scored[0].fact if self.scored else None

    @property
    def is_known(self) -> bool:
        return self.status == "ok"


def composite_score(
    similarity: float,
    confidence: float | None,
    age_ms: int,
    *,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> float:
    """``clamp(sim, 0, 1) × exp(-λ·age) × confidence``.

    ``λ`` is derived from the half-life (``exp(-λ·half_life) == 0.5``). ``age_ms`` is the gap from the
    fact's ``valid_from`` to the query anchor, floored at 0. A missing confidence counts as 1.0.
    Negative similarity (an unrelated vector) clamps to 0, so unrelated hits drive abstention.
    """
    sim = max(0.0, min(1.0, similarity))
    conf = 1.0 if confidence is None else max(0.0, min(1.0, confidence))
    age = max(0, age_ms)
    half_life_ms = max(1.0, half_life_days * _MS_PER_DAY)
    decay = math.exp(-math.log(2.0) * age / half_life_ms)
    return sim * decay * conf


def recall(
    store: Store,
    embedder: Embedder,
    query: str,
    *,
    as_of: int | None = None,
    k: int | None = None,
    clock: Clock,
    config: RecallConfig = _DEFAULT_RECALL_CONFIG,
) -> RecallResult:
    """Embed ``query`` (``search_query:`` prefix lives in the embedder), retrieve active facts
    (optionally as-of a world time), rank by :func:`composite_score`, abstain below the threshold, and
    bump access counters on what is returned.

    ``k`` defaults to ``config.k`` (a single source of truth); pass ``k`` explicitly to override the
    config for one call. For ``as_of`` queries, recency is anchored to ``as_of`` rather than wall-clock.
    """
    k = config.k if k is None else k
    q_emb = embedder.embed_query(query)
    anchor = clock.now_ms() if as_of is None else as_of
    pool = max(k * config.overfetch, k)
    candidates = store.search(
        q_emb,
        limit=pool,
        overfetch=config.overfetch,
        as_of_valid=as_of,
    )
    for sc in candidates:
        age = anchor - sc.fact.valid_from
        sc.composite = composite_score(
            sc.similarity, sc.fact.confidence, age, half_life_days=config.half_life_days
        )
    # Rank by composite desc; deterministic tiebreak on distance asc then id asc.
    candidates.sort(key=lambda s: (-(s.composite or 0.0), s.distance, s.fact.id or 0))
    top = candidates[:k]

    now = clock.now_ms()
    for sc in top:
        if sc.fact.id is not None:
            store.bump_access(sc.fact.id, now)

    best = top[0].composite if top else 0.0
    status = "ok" if best >= config.abstain_threshold else "unknown"
    return RecallResult(status=status, query=query, scored=top)


__all__ = [
    "RecallConfig",
    "RecallResult",
    "composite_score",
    "recall",
    "DEFAULT_HALF_LIFE_DAYS",
    "DEFAULT_ABSTAIN_THRESHOLD",
]
