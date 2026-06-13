"""The write/reconcile pipeline — where conflict-awareness lives.

``decide`` is a **pure, table-driven** function over already-classified ``(incumbent, result)`` pairs;
it is exhaustively unit-tested with exact assertions. ``ingest_fact`` is the impure wrapper: it
gathers incumbents (structural same-slot ∪ semantic KNN), runs the injected classifier, calls
``decide``, and applies the resulting action via ``versioning`` / ``store`` with an audit trail.

The encoded thesis: **uncertainty coexists, it never deletes.** No branch hard-deletes; the most
destructive action (supersede) is reversible. A single low-trust source cannot flip a high-trust
belief — it is quarantined and a ``conflicts`` row is opened.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ports import AuditAction, CandidateFact, Classifier, ClassifierResult, Clock, Fact
from .store import Store


@dataclass(frozen=True, slots=True)
class PolicyConfig:
    uncertainty_margin: float = 0.20
    confidence_epsilon: float = 0.05
    quarantine_trust_floor: int = 1
    knn_limit: int = 10
    knn_overfetch: int = 4
    require_corroboration_for_equal_trust: bool = True
    trust_override_rule: str = "strict_gt"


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
ACTION_PRIORITY = (
    AuditAction.QUARANTINE,
    AuditAction.SKIP,
    AuditAction.MERGE,
    AuditAction.SUPERSEDE,
    AuditAction.ASSERT,
)


def decide(
    candidate: CandidateFact,
    classified: list[tuple[Fact, ClassifierResult]],
    policy: PolicyConfig = _DEFAULT_POLICY,
) -> Decision:
    """Pure reconciliation policy. Given a candidate and its incumbents with NLI results, return the
    single :class:`Decision`. Low-margin contradiction/entailment is downgraded to UNCERTAIN before
    the table is consulted; multi-incumbent conflicts resolve by :data:`ACTION_PRIORITY`."""
    raise NotImplementedError


def ingest_fact(
    store: Store,
    candidate: CandidateFact,
    *,
    classifier: Classifier,
    clock: Clock,
    policy: PolicyConfig = _DEFAULT_POLICY,
) -> Decision:
    """Reconcile one candidate into the store: gather incumbents, classify, :func:`decide`, apply."""
    raise NotImplementedError


def ingest(
    store: Store,
    candidates: list[CandidateFact],
    *,
    classifier: Classifier,
    clock: Clock,
    policy: PolicyConfig = _DEFAULT_POLICY,
) -> list[Decision]:
    """Batch wrapper over :func:`ingest_fact`."""
    raise NotImplementedError


__all__ = ["PolicyConfig", "Decision", "ACTION_PRIORITY", "decide", "ingest_fact", "ingest"]
