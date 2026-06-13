"""The read path: retrieve, rank, and abstain.

``recall`` embeds the query, over-fetches active candidates from the store, ranks them by a composite
of semantic similarity, recency decay, and confidence, and — crucially — returns ``status="unknown"``
when the best candidate is too weak, rather than confabulating.
"""

from __future__ import annotations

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


#: Shared immutable default so signatures avoid a call-in-default (a frozen dataclass is safe to share).
_DEFAULT_RECALL_CONFIG = RecallConfig()


@dataclass(slots=True)
class RecallResult:
    """Outcome of a recall. ``status`` is ``"ok"`` or ``"unknown"`` (abstention)."""

    status: str
    query: str
    scored: list[ScoredFact] = field(default_factory=list)

    @property
    def top(self) -> Fact | None:
        return self.scored[0].fact if self.scored else None


def composite_score(
    similarity: float,
    confidence: float | None,
    age_ms: int,
    *,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
) -> float:
    """``norm(sim) × exp(-λ·age) × confidence``. Pure and deterministic; unit-tested directly.

    ``λ`` is derived from the half-life. ``age_ms`` is measured from the fact's ``valid_from`` to the
    query anchor (wall-clock now, or ``as_of`` for time-travel queries) and floored at 0.
    """
    raise NotImplementedError


def recall(
    store: Store,
    embedder: Embedder,
    query: str,
    *,
    as_of: int | None = None,
    k: int = 5,
    clock: Clock,
    config: RecallConfig = _DEFAULT_RECALL_CONFIG,
) -> RecallResult:
    """Embed ``query`` (``search_query:`` prefix), retrieve active facts (optionally as-of a world
    time), rank by :func:`composite_score`, and abstain below ``config.abstain_threshold``.

    For ``as_of`` queries, recency is anchored to ``as_of`` rather than wall-clock.
    """
    raise NotImplementedError


__all__ = [
    "RecallConfig",
    "RecallResult",
    "composite_score",
    "recall",
    "DEFAULT_HALF_LIFE_DAYS",
    "DEFAULT_ABSTAIN_THRESHOLD",
]
