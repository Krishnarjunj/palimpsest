"""Bitemporal correctness: assertion, supersession, retraction, and time-travel reads.

Both axes are half-open ``[from, to)``. ``valid_*`` is world time; ``recorded_at`` / ``superseded_at``
is system time. Supersession is *append-only on the system axis*: it closes the incumbent's system
axis and inserts a new active version — it NEVER edits the incumbent's valid axis. Retraction is a
valid-time cut recorded as a new system version. Every mutation writes an audit record.
"""

from __future__ import annotations

from .ports import Clock, Fact
from .store import Store


class AlreadySuperseded(Exception):
    """Raised when superseding a fact whose system axis is already closed (double-supersede guard)."""


def assert_fact(
    store: Store,
    *,
    entity_id: str,
    attribute: str,
    value: str | None = None,
    value_num: float | None = None,
    valid_from: int | None = None,
    confidence: float | None = None,
    trust_level: int = 0,
    source: str | None = None,
    embedding: object | None = None,
    episode_id: int | None = None,
    clock: Clock,
) -> Fact:
    """Insert a new active fact. ``valid_from`` defaults to ``clock.now_ms()``; ``recorded_at`` is
    always ``clock.now_ms()``. Does no conflict checking — that is ``conflict.ingest_fact``'s job."""
    raise NotImplementedError


def supersede(
    store: Store,
    incumbent_id: int,
    candidate: Fact,
    *,
    clock: Clock,
    reason: str,
) -> Fact:
    """Close the incumbent's system axis (``superseded_at = now``, ``status = superseded``) and insert
    ``candidate`` as the new active version. Writes an audit record. Raises :class:`AlreadySuperseded`
    if the incumbent is already system-closed."""
    raise NotImplementedError


def retract(
    store: Store,
    fact_id: int,
    *,
    valid_to: int,
    clock: Clock,
    reason: str,
) -> Fact:
    """Cut a fact's world-time validity at ``valid_to`` by recording a new system version (the old
    system version is closed; the new one carries the shortened valid interval)."""
    raise NotImplementedError


def current(
    store: Store,
    entity_id: str,
    attribute: str,
    *,
    as_of_system: int | None = None,
) -> list[Fact]:
    """The system-current active facts for a slot (optionally as the store knew it at ``as_of_system``)."""
    raise NotImplementedError


def as_of(
    store: Store,
    entity_id: str,
    attribute: str,
    *,
    valid_t: int,
    system_t: int | None = None,
) -> list[Fact]:
    """Time-travel read: facts true at world-time ``valid_t`` as the system knew it at ``system_t``."""
    raise NotImplementedError


def timeline(store: Store, entity_id: str, attribute: str) -> list[Fact]:
    """Full version history of a slot, ordered by ``valid_from`` then ``recorded_at``."""
    raise NotImplementedError


__all__ = [
    "AlreadySuperseded",
    "assert_fact",
    "supersede",
    "retract",
    "current",
    "as_of",
    "timeline",
]
