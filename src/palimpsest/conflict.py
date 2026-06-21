"""The write/reconcile pipeline — where conflict-awareness lives.

``decide`` is a **pure, table-driven** function over already-classified ``(incumbent, result)`` pairs;
it is exhaustively unit-tested with exact assertions. ``ingest_fact`` is the impure wrapper: it
gathers incumbents (structural same-slot ∪ semantic KNN), runs the injected classifier, calls
``decide``, and applies the resulting action via ``versioning`` / ``store`` with an audit trail.

The encoded thesis: **uncertainty coexists, it never deletes.** No branch hard-deletes; the most
destructive action (supersede) is reversible. A single low-trust source cannot flip a high-trust
belief — it is quarantined and a ``conflicts`` row is opened.

Determinism boundary: ``decide`` is pure over ``(candidate, [(incumbent, ClassifierResult)], policy)``
— the probabilistic NLI verdict enters only as the injected :class:`ClassifierResult`, so the policy
is unit-tested with exact ``assert ==`` while the classifier itself is validated statistically.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import versioning
from .ports import (
    INF,
    AuditAction,
    AuditEntry,
    CandidateFact,
    Classifier,
    ClassifierResult,
    Clock,
    Conflict,
    ConflictState,
    Fact,
    FactStatus,
    NliLabel,
)
from .store import Store


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    """The tunable knobs of the reconciliation policy. A frozen dataclass so the default instance is
    safe to share as a signature default.

    ``uncertainty_margin``
        Below this NLI margin (top minus second-best class probability), a ``CONTRADICTION`` /
        ``ENTAILMENT`` verdict is downgraded to :attr:`NliLabel.UNCERTAIN` before the table is
        consulted, so a low-confidence head never drives a destructive action.
    ``equal_trust_supersedes``
        At *equal* trust, whether a contradicting candidate supersedes the incumbent (recency wins —
        the normal knowledge-update path). Poisoning resistance is independent of this knob: a
        candidate whose trust is strictly *lower* than the incumbent is always quarantined.
    ``knn_limit`` / ``knn_overfetch``
        Semantic-incumbent gathering in :func:`ingest_fact` (the store over-fetches ``k`` because the
        bitemporal/status post-filter drops rows).
    """

    uncertainty_margin: float = 0.20
    equal_trust_supersedes: bool = True
    knn_limit: int = 10
    knn_overfetch: int = 4


@dataclass(frozen=True, slots=True)
class Decision:
    """The pure verdict for one candidate against its incumbents."""

    action: AuditAction
    reason_code: str
    detail: str
    incumbent_fact_id: int | None = None
    label: str | None = None


#: Shared immutable default so signatures avoid a call-in-default (a frozen dataclass is safe to share).
_DEFAULT_POLICY = PolicyConfig()


#: Conservatism priority when multiple incumbents yield different actions (most conservative wins).
#: Quarantine (protect the belief) beats skip (do nothing) beats merge (augment) beats supersede
#: (retire a belief, reversibly) beats assert (add a new belief).
ACTION_PRIORITY = (
    AuditAction.QUARANTINE,
    AuditAction.SKIP,
    AuditAction.MERGE,
    AuditAction.SUPERSEDE,
    AuditAction.ASSERT,
)


# --------------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------------


def _norm(value: str | None) -> str:
    return (value or "").strip().casefold()


def _same_value(candidate: CandidateFact, incumbent: Fact) -> bool:
    """Two facts carry the same value when their numeric values match (when either is numeric) and
    their normalized string values match. Guards against a contradicting NLI verdict on two literally
    identical facts."""
    if candidate.value_num is not None or incumbent.value_num is not None:
        return candidate.value_num == incumbent.value_num and _norm(candidate.value) == _norm(incumbent.value)
    return _norm(candidate.value) == _norm(incumbent.value)


def _is_same_slot(candidate: CandidateFact, incumbent: Fact) -> bool:
    return candidate.entity_id == incumbent.entity_id and candidate.attribute == incumbent.attribute


def _downgrade(result: ClassifierResult, policy: PolicyConfig) -> NliLabel:
    """A low-margin CONTRADICTION/ENTAILMENT becomes UNCERTAIN; NEUTRAL passes through unchanged."""
    if result.label in (NliLabel.CONTRADICTION, NliLabel.ENTAILMENT) and result.margin < policy.uncertainty_margin:
        return NliLabel.UNCERTAIN
    return result.label


def _trust_resolve(candidate: CandidateFact, incumbent: Fact, policy: PolicyConfig) -> tuple[AuditAction, str]:
    """A same-slot contradiction, resolved by trust. Strictly-higher trust supersedes; strictly-lower
    trust is quarantined (poisoning resistance); equal trust follows ``equal_trust_supersedes``."""
    ct, it = candidate.trust_level, incumbent.trust_level
    if ct > it:
        return AuditAction.SUPERSEDE, "contradiction_higher_trust"
    if ct < it:
        return AuditAction.QUARANTINE, "contradiction_lower_trust"
    if policy.equal_trust_supersedes:
        return AuditAction.SUPERSEDE, "contradiction_recency"
    return AuditAction.QUARANTINE, "contradiction_equal_trust"


def _imply(
    candidate: CandidateFact,
    incumbent: Fact,
    label: NliLabel,
    same_slot: bool,
    policy: PolicyConfig,
) -> tuple[AuditAction, str]:
    """The action a single incumbent implies for the candidate."""
    if same_slot and _same_value(candidate, incumbent):
        return AuditAction.SKIP, "duplicate"
    if label is NliLabel.CONTRADICTION:
        if same_slot:
            return _trust_resolve(candidate, incumbent, policy)
        return AuditAction.QUARANTINE, "cross_slot_contradiction"
    if label is NliLabel.UNCERTAIN:
        return AuditAction.QUARANTINE, "uncertain"
    if label is NliLabel.ENTAILMENT:
        return (AuditAction.MERGE, "corroboration") if same_slot else (AuditAction.SKIP, "entailed_neighbor")
    # NEUTRAL: a same-slot different value coexists (multi-valued attribute); a different slot is
    # simply unrelated. Both raise no objection, so both map to ASSERT (the lowest priority).
    return (AuditAction.ASSERT, "coexist") if same_slot else (AuditAction.ASSERT, "unrelated")


def _primary(pairs: list[tuple[Fact, ClassifierResult]]) -> Fact:
    """The deterministic representative incumbent of a set — lowest id."""
    return min((f for f, _ in pairs), key=lambda f: f.id or 0)


# --------------------------------------------------------------------------------------------------
# The pure policy
# --------------------------------------------------------------------------------------------------


def decide(
    candidate: CandidateFact,
    classified: list[tuple[Fact, ClassifierResult]],
    policy: PolicyConfig = _DEFAULT_POLICY,
) -> Decision:
    """Pure reconciliation policy. Given a candidate and its incumbents with NLI results, return the
    single :class:`Decision`. Low-margin contradiction/entailment is downgraded to UNCERTAIN before
    the table is consulted; multi-incumbent conflicts resolve by :data:`ACTION_PRIORITY`."""
    # Negation is a structural intent ("no longer X"), independent of NLI. A *valued* negation
    # ("no longer has a dog") retracts the same-slot incumbent whose value matches; a *bare* negation
    # ("no longer has pets") retracts the oldest belief in the slot. A multi-valued slot keeps its
    # other values — clearing every value of a slot in one negation is intentionally out of scope.
    if candidate.polarity == "negate":
        same_slot = [(f, r) for f, r in classified if _is_same_slot(candidate, f)]
        if same_slot:
            inc = None
            if candidate.value is not None:
                inc = next(
                    (f for f, _ in sorted(same_slot, key=lambda p: p[0].id or 0) if _same_value(candidate, f)),
                    None,
                )
            inc = inc or _primary(same_slot)
            return Decision(
                AuditAction.RETRACT, "negation",
                f"retract {inc.entity_id}.{inc.attribute}={inc.value}", inc.id, None,
            )
        return Decision(AuditAction.SKIP, "negation_no_target", "no incumbent to retract", None, None)

    if not classified:
        return Decision(AuditAction.ASSERT, "novel", "no incumbents for slot", None, None)

    # One implied action per incumbent, then the most conservative wins (ties → lowest incumbent id).
    implications: list[tuple[AuditAction, Fact, NliLabel, str]] = []
    for incumbent, result in classified:
        label = _downgrade(result, policy)
        action, reason = _imply(candidate, incumbent, label, _is_same_slot(candidate, incumbent), policy)
        implications.append((action, incumbent, label, reason))

    action, incumbent, label, reason = min(
        implications, key=lambda im: (ACTION_PRIORITY.index(im[0]), im[1].id or 0)
    )
    incumbent_id = None if action is AuditAction.ASSERT else incumbent.id
    detail = f"{reason}: {candidate.entity_id}.{candidate.attribute}={candidate.value} vs incumbent {incumbent.id}"
    return Decision(action, reason, detail, incumbent_id, str(label))


# --------------------------------------------------------------------------------------------------
# The impure pipeline
# --------------------------------------------------------------------------------------------------


def _candidate_surface(candidate: CandidateFact) -> str:
    if candidate.surface_form:
        return candidate.surface_form
    val = candidate.value if candidate.value is not None else candidate.value_num
    return f"{candidate.entity_id} {candidate.attribute} {val}"


def _fact_surface(fact: Fact) -> str:
    val = fact.value if fact.value is not None else fact.value_num
    return f"{fact.entity_id} {fact.attribute} {val}"


def _candidate_to_fact(candidate: CandidateFact, *, now: int, status: FactStatus) -> Fact:
    return Fact(
        entity_id=candidate.entity_id,
        attribute=candidate.attribute,
        valid_from=candidate.occurred_at if candidate.occurred_at is not None else now,
        recorded_at=now,
        value=candidate.value,
        value_num=candidate.value_num,
        episode_id=candidate.episode_id,
        status=status,
        confidence=candidate.confidence,
        trust_level=candidate.trust_level,
        source=candidate.source,
    )


def _gather_incumbents(store: Store, candidate: CandidateFact, policy: PolicyConfig) -> list[Fact]:
    """Same-slot active facts (structural, always included) ∪ active semantic KNN neighbors."""
    incumbents = store.current_facts_for_slot(candidate.entity_id, candidate.attribute)
    seen = {f.id for f in incumbents}
    for scored in store.search(
        candidate.embedding,
        limit=policy.knn_limit,
        overfetch=policy.knn_overfetch,
        statuses=(FactStatus.ACTIVE,),
    ):
        if scored.fact.id not in seen:
            seen.add(scored.fact.id)
            incumbents.append(scored.fact)
    return incumbents


def _apply(store: Store, candidate: CandidateFact, decision: Decision, *, clock: Clock, now: int) -> None:
    """Carry out the decided action against the store, with an audit (and, for quarantine, a conflict)."""
    action = decision.action
    if action is AuditAction.ASSERT:
        versioning.assert_fact(
            store,
            entity_id=candidate.entity_id,
            attribute=candidate.attribute,
            value=candidate.value,
            value_num=candidate.value_num,
            valid_from=candidate.occurred_at,
            confidence=candidate.confidence,
            trust_level=candidate.trust_level,
            source=candidate.source,
            embedding=candidate.embedding,
            episode_id=candidate.episode_id,
            clock=clock,
        )
        return

    if action is AuditAction.SUPERSEDE:
        successor = _candidate_to_fact(candidate, now=now, status=FactStatus.ACTIVE)
        versioning.supersede(
            store, decision.incumbent_fact_id, successor,
            embedding=candidate.embedding, clock=clock, reason=decision.reason_code,
        )
        return

    if action is AuditAction.RETRACT:
        incumbent = store.get_fact(decision.incumbent_fact_id)
        cut = candidate.occurred_at if candidate.occurred_at is not None else now
        if incumbent is not None and cut <= incumbent.valid_from:
            cut = incumbent.valid_from + 1  # keep the half-open interval non-empty
        versioning.retract(store, decision.incumbent_fact_id, valid_to=cut, clock=clock, reason=decision.reason_code)
        return

    if action is AuditAction.QUARANTINE:
        with store.tx():
            quarantined = _candidate_to_fact(candidate, now=now, status=FactStatus.QUARANTINED)
            qid = store.add_fact(quarantined, candidate.embedding)
            conflict_id = store.add_conflict(
                Conflict(
                    entity_id=candidate.entity_id,
                    attribute=candidate.attribute,
                    label=decision.label or NliLabel.CONTRADICTION.value,
                    detail=decision.detail,
                    incumbent_fact_id=decision.incumbent_fact_id,
                    candidate_fact_id=qid,
                    created_at=now,
                )
            )
            store.add_audit(
                AuditEntry(
                    action=AuditAction.QUARANTINE, reason=decision.reason_code, at=now,
                    fact_id=qid, related_fact_id=decision.incumbent_fact_id, conflict_id=conflict_id,
                )
            )
        return

    if action is AuditAction.MERGE:
        with store.tx():
            incumbent = store.get_fact(decision.incumbent_fact_id)
            if incumbent is not None and candidate.confidence is not None:
                base = incumbent.confidence if incumbent.confidence is not None else 0.0
                store.set_fact_fields(incumbent.id, confidence=max(base, candidate.confidence))
            store.add_audit(
                AuditEntry(action=AuditAction.MERGE, reason=decision.reason_code, at=now,
                           fact_id=decision.incumbent_fact_id)
            )
        return

    # SKIP — nothing changes, but the no-op is recorded for the audit trail.
    store.add_audit(
        AuditEntry(action=AuditAction.SKIP, reason=decision.reason_code, at=now,
                   fact_id=decision.incumbent_fact_id)
    )


def ingest_fact(
    store: Store,
    candidate: CandidateFact,
    *,
    classifier: Classifier,
    clock: Clock,
    policy: PolicyConfig = _DEFAULT_POLICY,
) -> Decision:
    """Reconcile one candidate into the store: gather incumbents, classify, :func:`decide`, apply."""
    now = clock.now_ms()
    incumbents = _gather_incumbents(store, candidate, policy)
    surface = _candidate_surface(candidate)
    classified = [(inc, classifier.classify(_fact_surface(inc), surface)) for inc in incumbents]
    decision = decide(candidate, classified, policy)
    _apply(store, candidate, decision, clock=clock, now=now)
    return decision


def ingest(
    store: Store,
    candidates: list[CandidateFact],
    *,
    classifier: Classifier,
    clock: Clock,
    policy: PolicyConfig = _DEFAULT_POLICY,
) -> list[Decision]:
    """Batch wrapper over :func:`ingest_fact`."""
    return [ingest_fact(store, c, classifier=classifier, clock=clock, policy=policy) for c in candidates]


# --------------------------------------------------------------------------------------------------
# Review surface
# --------------------------------------------------------------------------------------------------


def conflicts(store: Store, entity_id: str | None = None, attribute: str | None = None) -> list[Conflict]:
    """The open review surface: the conflicts a write could not safely auto-apply (the quarantines),
    optionally filtered to a slot. This is what a human or agent triages."""
    return store.open_conflicts(entity_id, attribute)


def resolve_conflict(
    store: Store, conflict_id: int, *, accept: bool, clock: Clock, reason: str | None = None
) -> Conflict | None:
    """Resolve an open conflict. ``accept=True`` **promotes** the quarantined candidate over the
    incumbent (the candidate becomes the active belief, the incumbent is system-closed — a deferred
    supersession); ``accept=False`` **dismisses** the candidate (archived) and keeps the incumbent.
    Either way the conflict is marked resolved. Returns the resolved :class:`Conflict`, or ``None`` if
    it was unknown or already resolved."""
    now = clock.now_ms()
    conflict = store.get_conflict(conflict_id)
    if conflict is None or conflict.state is ConflictState.RESOLVED:
        return None
    candidate = store.get_fact(conflict.candidate_fact_id) if conflict.candidate_fact_id is not None else None
    incumbent = store.get_fact(conflict.incumbent_fact_id) if conflict.incumbent_fact_id is not None else None
    with store.tx():
        if accept and candidate is not None:
            if incumbent is not None and incumbent.superseded_at == INF:
                store.set_fact_fields(incumbent.id, status=FactStatus.SUPERSEDED, superseded_at=now)
            store.set_fact_fields(candidate.id, status=FactStatus.ACTIVE)
            store.add_audit(
                AuditEntry(
                    action=AuditAction.SUPERSEDE, reason=reason or "conflict_accepted", at=now,
                    fact_id=candidate.id, related_fact_id=incumbent.id if incumbent else None,
                    conflict_id=conflict_id,
                )
            )
        elif candidate is not None:
            store.set_fact_fields(candidate.id, status=FactStatus.ARCHIVED)
            store.add_audit(
                AuditEntry(
                    action=AuditAction.ARCHIVE, reason=reason or "conflict_rejected", at=now,
                    fact_id=candidate.id, conflict_id=conflict_id,
                )
            )
        store.resolve_conflict(conflict_id, now)
    return store.get_conflict(conflict_id)


__all__ = [
    "PolicyConfig",
    "Decision",
    "ACTION_PRIORITY",
    "decide",
    "ingest_fact",
    "ingest",
    "conflicts",
    "resolve_conflict",
]
