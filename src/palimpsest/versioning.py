"""Bitemporal correctness: assertion, supersession, retraction, and time-travel reads.

Both axes are half-open ``[from, to)``. ``valid_*`` is world time; ``recorded_at`` / ``superseded_at``
is system time. Supersession is *append-only on the system axis*: it closes the incumbent's system
axis and inserts a new active version — it NEVER edits the incumbent's valid axis. Retraction is a
valid-time cut recorded as a new system version. Every mutation writes an audit record.

This layer is pure over ``(store, injected Clock)``: given a :class:`~palimpsest.ports.Clock` it is
fully deterministic and unit-tested with exact assertions.
"""

from __future__ import annotations

from dataclasses import replace

from .ports import (
    INF,
    AuditAction,
    AuditEntry,
    Clock,
    Fact,
    FactStatus,
    Vector,
)
from .store import Store


class AlreadySuperseded(Exception):
    """Raised when superseding/retracting a fact whose system axis is already closed."""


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
    embedding: Vector | None = None,
    episode_id: int | None = None,
    clock: Clock,
) -> Fact:
    """Insert a new active fact. ``valid_from`` defaults to now; ``recorded_at`` is always now. Does
    no conflict checking — that is ``conflict.ingest_fact``'s job."""
    now = clock.now_ms()
    fact = Fact(
        entity_id=entity_id,
        attribute=attribute,
        valid_from=now if valid_from is None else valid_from,
        recorded_at=now,
        value=value,
        value_num=value_num,
        episode_id=episode_id,
        status=FactStatus.ACTIVE,
        confidence=confidence,
        trust_level=trust_level,
        valid_to=INF,
        superseded_at=INF,
        source=source,
    )
    with store.tx():
        fid = store.add_fact(fact, embedding)
        store.add_audit(AuditEntry(action=AuditAction.ASSERT, reason="assert", at=now, fact_id=fid))
    return fact


def supersede(
    store: Store,
    incumbent_id: int,
    candidate: Fact,
    *,
    embedding: Vector | None = None,
    clock: Clock,
    reason: str,
) -> Fact:
    """Close the incumbent's system axis and insert ``candidate`` as the new active version. The
    incumbent's *valid* axis is left untouched (append-only). Raises :class:`AlreadySuperseded` if the
    incumbent is already system-closed."""
    now = clock.now_ms()
    incumbent = store.get_fact(incumbent_id)
    if incumbent is None:
        raise ValueError(f"no such incumbent fact id={incumbent_id}")
    if incumbent.superseded_at != INF:
        raise AlreadySuperseded(f"fact id={incumbent_id} is already superseded")

    # The candidate's valid_from is authoritative (the caller / conflict pipeline sets it to the
    # successor's world-time onset). Supersede only stamps the system axis and clears the id.
    candidate = replace(
        candidate,
        recorded_at=now,
        valid_to=INF,
        superseded_at=INF,
        status=FactStatus.ACTIVE,
        id=None,
    )
    with store.tx():
        store.set_fact_fields(incumbent_id, status=FactStatus.SUPERSEDED, superseded_at=now)
        cand_id = store.add_fact(candidate, embedding)
        store.add_audit(
            AuditEntry(
                action=AuditAction.SUPERSEDE,
                reason=reason,
                at=now,
                fact_id=cand_id,
                related_fact_id=incumbent_id,
            )
        )
    return candidate


def retract(
    store: Store,
    fact_id: int,
    *,
    valid_to: int,
    clock: Clock,
    reason: str,
    embedding: Vector | None = None,
) -> Fact:
    """Cut a fact's world-time validity at ``valid_to`` by recording a new system version: the old
    system version is closed, and a new active version carries the shortened ``[valid_from, valid_to)``
    interval."""
    now = clock.now_ms()
    old = store.get_fact(fact_id)
    if old is None:
        raise ValueError(f"no such fact id={fact_id}")
    if old.superseded_at != INF:
        raise AlreadySuperseded(f"fact id={fact_id} is already superseded")
    if valid_to <= old.valid_from:
        raise ValueError(f"valid_to {valid_to} must be after valid_from {old.valid_from}")

    new = replace(old, recorded_at=now, valid_to=valid_to, superseded_at=INF,
                       status=FactStatus.ACTIVE, id=None)
    with store.tx():
        store.set_fact_fields(fact_id, status=FactStatus.SUPERSEDED, superseded_at=now)
        new_id = store.add_fact(new, embedding)
        store.add_audit(
            AuditEntry(action=AuditAction.RETRACT, reason=reason, at=now, fact_id=new_id,
                       related_fact_id=fact_id)
        )
    return new


def current(
    store: Store,
    entity_id: str,
    attribute: str,
    *,
    as_of_system: int | None = None,
) -> list[Fact]:
    """The system-current active facts for a slot. With ``as_of_system`` set, the facts the store
    considered live at that system time (``recorded_at <= t < superseded_at``)."""
    if as_of_system is None:
        return store.current_facts_for_slot(entity_id, attribute)
    return [
        f
        for f in store.facts_for_slot(entity_id, attribute)
        if f.recorded_at <= as_of_system < f.superseded_at
    ]


def as_of(
    store: Store,
    entity_id: str,
    attribute: str,
    *,
    valid_t: int,
    system_t: int | None = None,
) -> list[Fact]:
    """Time-travel read: facts true at world-time ``valid_t``, as the system knew it at ``system_t``
    (or as the system currently knows it when ``system_t`` is ``None``)."""
    out = []
    for f in store.facts_for_slot(entity_id, attribute):
        if not (f.valid_from <= valid_t < f.valid_to):
            continue
        if system_t is None:
            if f.superseded_at != INF:
                continue
        elif not (f.recorded_at <= system_t < f.superseded_at):
            continue
        out.append(f)
    return out


def timeline(store: Store, entity_id: str, attribute: str) -> list[Fact]:
    """Full version history of a slot, ordered by ``valid_from`` then ``recorded_at``."""
    return store.facts_for_slot(entity_id, attribute)


__all__ = [
    "AlreadySuperseded",
    "assert_fact",
    "supersede",
    "retract",
    "current",
    "as_of",
    "timeline",
]
