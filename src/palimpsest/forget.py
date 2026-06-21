"""Policy-driven forgetting: decay, archive, restore, purge, redact.

Forgetting is reversible by default. ``run_decay`` soft-deletes (archives) facts that are
long-superseded, low-confidence-and-unaccessed past an age, or past an explicit TTL. ``dry_run`` is
the default; hard purge is opt-in (and never happens inside ``run_decay`` — only via the explicit
``purge`` / ``redact`` calls, which a caller gates on ``DecayPolicy.allow_hard_purge``). **Invariant:**
forgetting never touches ``episodes`` — semantic memory is derived and rebuildable, episodic memory is
sacred. Age comparisons are ``>=`` against pinned boundaries for determinism.

Archive is a pure status flip (``status = archived``), so an archived fact drops out of recall and
``current`` but stays in ``timeline`` — "retired, still retrievable via history". ``restore`` returns it
to whichever status the system axis implies (superseded if its system version is closed, else active),
so restoring a retired predecessor never resurrects it as a second live belief.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ports import INF, AuditAction, AuditEntry, Clock, Fact, FactStatus
from .store import Store

_DAY_MS = 86_400_000


@dataclass(frozen=True, slots=True)
class DecayPolicy:
    superseded_grace_days: float = 90.0
    low_confidence_threshold: float = 0.3
    unaccessed_age_days: float = 180.0
    ttl_days: float | None = None
    allow_hard_purge: bool = False


#: Shared immutable default so signatures avoid a call-in-default (a frozen dataclass is safe to share).
_DEFAULT_DECAY_POLICY = DecayPolicy()


@dataclass(slots=True)
class DecayReport:
    """Summary of a decay pass. In ``dry_run`` mode ``archived_ids`` lists what *would* be archived."""

    dry_run: bool
    archived_ids: list[int] = field(default_factory=list)
    reasons: dict[int, str] = field(default_factory=dict)


def _decay_reason(store: Store, fact: Fact, policy: DecayPolicy, now: int) -> str | None:
    """The first decay rule a fact trips, or ``None``. Order is fixed for determinism."""
    if (
        fact.status is FactStatus.SUPERSEDED
        and fact.superseded_at != INF
        and now - fact.superseded_at >= policy.superseded_grace_days * _DAY_MS
    ):
        return "superseded_grace"
    if policy.ttl_days is not None and now - fact.recorded_at >= policy.ttl_days * _DAY_MS:
        return "ttl_expired"
    if fact.confidence is not None and fact.confidence < policy.low_confidence_threshold:
        _count, last_accessed = store.access_for(fact.id)
        reference = last_accessed if last_accessed > 0 else fact.recorded_at
        if now - reference >= policy.unaccessed_age_days * _DAY_MS:
            return "low_confidence_unaccessed"
    return None


def run_decay(
    store: Store,
    policy: DecayPolicy = _DEFAULT_DECAY_POLICY,
    *,
    clock: Clock,
    dry_run: bool = True,
) -> DecayReport:
    """Scan facts and archive those matching the policy. Never deletes ``episodes``. Already-archived
    and quarantined facts are skipped (the latter belong to the conflict review surface, not decay)."""
    now = clock.now_ms()
    report = DecayReport(dry_run=dry_run)
    for fact in store.all_facts():
        if fact.status in (FactStatus.ARCHIVED, FactStatus.QUARANTINED) or fact.id is None:
            continue
        reason = _decay_reason(store, fact, policy, now)
        if reason is None:
            continue
        report.archived_ids.append(fact.id)
        report.reasons[fact.id] = reason
        if not dry_run:
            archive(store, fact.id, clock=clock, reason=reason)
    return report


def archive(store: Store, fact_id: int, *, clock: Clock, reason: str) -> None:
    """Soft-delete: set ``status = archived`` and write an audit record. Reversible via :func:`restore`."""
    now = clock.now_ms()
    if store.get_fact(fact_id) is None:
        raise ValueError(f"no such fact id={fact_id}")
    with store.tx():
        store.set_fact_fields(fact_id, status=FactStatus.ARCHIVED)
        store.add_audit(AuditEntry(action=AuditAction.ARCHIVE, reason=reason, at=now, fact_id=fact_id))


def restore(store: Store, fact_id: int, *, clock: Clock, reason: str = "manual restore") -> None:
    """Reverse an archive. The prior status is reconstructed from the system axis: a fact whose system
    version is closed returns to ``superseded``; otherwise to ``active`` (so a restored predecessor does
    not reappear as a second live belief)."""
    now = clock.now_ms()
    fact = store.get_fact(fact_id)
    if fact is None:
        raise ValueError(f"no such fact id={fact_id}")
    prior = FactStatus.SUPERSEDED if fact.superseded_at != INF else FactStatus.ACTIVE
    with store.tx():
        store.set_fact_fields(fact_id, status=prior)
        store.add_audit(AuditEntry(action=AuditAction.RESTORE, reason=reason, at=now, fact_id=fact_id))


def purge(store: Store, fact_id: int, *, clock: Clock, reason: str) -> None:
    """Hard delete (irreversible). Caller must have opted in via ``DecayPolicy.allow_hard_purge``. The
    PURGE audit row is written first and survives the fact it describes. Raises ``ValueError`` if the
    fact does not exist — so the immutable audit log never records a purge that did not happen
    (consistent with :func:`archive` / :func:`restore`)."""
    now = clock.now_ms()
    if store.get_fact(fact_id) is None:
        raise ValueError(f"no such fact id={fact_id}")
    with store.tx():
        store.add_audit(AuditEntry(action=AuditAction.PURGE, reason=reason, at=now, fact_id=fact_id))
        store.delete_fact(fact_id)


def redact(store: Store, *, entity_id: str, clock: Clock, reason: str = "right-to-be-forgotten") -> int:
    """Right-to-be-forgotten: purge all facts for an entity. Returns the number of rows removed. Each
    removal writes a REDACT audit record; ``episodes`` are never touched."""
    now = clock.now_ms()
    facts = store.facts_for_entity(entity_id)
    with store.tx():
        for fact in facts:
            store.add_audit(AuditEntry(action=AuditAction.REDACT, reason=reason, at=now, fact_id=fact.id))
            store.delete_fact(fact.id)
    return len(facts)


__all__ = ["DecayPolicy", "DecayReport", "run_decay", "archive", "restore", "purge", "redact"]
