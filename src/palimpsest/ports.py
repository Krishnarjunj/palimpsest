"""The cross-module contract.

Everything in Palimpsest conforms to the names and representations pinned here. The three original
design passes diverged on naming; the core engine's choices win, and this module is where they are
fixed so the interface, eval, and test layers cannot silently drift.

Key invariants (see ``docs/DECISIONS.md``):

* **Fact identity** is ``entity_id`` / ``attribute`` / ``value`` (+ ``value_num``), never
  subject / predicate / object. ``extract.Triple`` maps onto this at the ``to_candidates`` boundary.
* **Time** is integer epoch-milliseconds everywhere internally. Open-ended bounds use the sentinel
  :data:`INF`, *never* ``NULL`` — because ``sqlite-vec`` rejects ``NULL`` in ``vec0`` metadata
  filters. ISO-8601 rendering happens only at the MCP / eval boundary.
* The deterministic core depends on the probabilistic edges only through the :class:`Clock`,
  :class:`Classifier`, and :class:`Embedder` protocols, so it can be unit-tested with exact
  assertions against injected fakes.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, runtime_checkable

# --------------------------------------------------------------------------------------------------
# Sentinel
# --------------------------------------------------------------------------------------------------

#: Open-ended upper bound for bitemporal axes, in epoch-milliseconds. Chosen so it (a) is a plain
#: integer a ``vec0`` metadata filter accepts, (b) sorts after any realistic timestamp, and (c)
#: renders as a recognizable "year 9999" sentinel at display boundaries. NEVER use ``NULL`` for an
#: open bound anywhere a value can reach ``vec0``.
INF: int = 9_999_999_999_999

#: Human-facing rendering of an open ``valid_to`` / ``superseded_at`` bound.
DISPLAY_INF_ISO: str = "9999-12-31T23:59:59Z"

#: A dense embedding. Implementations return numpy arrays; ``Sequence[float]`` keeps ``ports`` free
#: of a hard numpy import while remaining structurally accurate.
Vector = Sequence[float]


# --------------------------------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------------------------------


class NliLabel(StrEnum):
    """Natural-language-inference label for (premise, hypothesis).

    ``UNCERTAIN`` is not produced by the model; the conflict policy downgrades a low-margin
    ``CONTRADICTION`` / ``ENTAILMENT`` to ``UNCERTAIN`` so a 3-class NLI head stays safe.
    """

    ENTAILMENT = "entailment"
    CONTRADICTION = "contradiction"
    NEUTRAL = "neutral"
    UNCERTAIN = "uncertain"


class FactStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    QUARANTINED = "quarantined"
    ARCHIVED = "archived"


class AuditAction(StrEnum):
    ASSERT = "assert"
    SUPERSEDE = "supersede"
    RETRACT = "retract"
    QUARANTINE = "quarantine"
    MERGE = "merge"
    SKIP = "skip"
    ARCHIVE = "archive"
    RESTORE = "restore"
    PURGE = "purge"
    REDACT = "redact"


class ConflictState(StrEnum):
    OPEN = "open"
    RESOLVED = "resolved"


# --------------------------------------------------------------------------------------------------
# Injected protocols (the determinism boundary)
# --------------------------------------------------------------------------------------------------


@runtime_checkable
class Clock(Protocol):
    """A source of the current time in epoch-milliseconds. Injected so the core is deterministic."""

    def now_ms(self) -> int: ...


@dataclass(frozen=True, slots=True)
class ClassifierResult:
    """Output of an NLI classification.

    ``margin`` is the gap between the top and second-best class probabilities; the conflict policy
    uses it to downgrade low-confidence verdicts to :attr:`NliLabel.UNCERTAIN`.
    """

    label: NliLabel
    score: float
    margin: float


@runtime_checkable
class Classifier(Protocol):
    """Classifies whether ``hypothesis`` is entailed / contradicted by ``premise``."""

    def classify(self, premise: str, hypothesis: str) -> ClassifierResult: ...


@runtime_checkable
class Embedder(Protocol):
    """Turns text into dense vectors.

    The ``search_document:`` / ``search_query:`` prefix discipline (the nomic prefix trap) is baked
    into implementations, not call sites — hence the split ``embed_documents`` / ``embed_query``.
    """

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


class SystemClock:
    """Production :class:`Clock` backed by the wall clock. Tests inject ``FixedClock`` instead."""

    def now_ms(self) -> int:  # pragma: no cover - trivial wall-clock read
        return time.time_ns() // 1_000_000


# --------------------------------------------------------------------------------------------------
# Domain dataclasses
# --------------------------------------------------------------------------------------------------


@dataclass(slots=True)
class Fact:
    """A versioned belief. ``id`` is ``None`` until the row is inserted.

    Both temporal axes are half-open ``[from, to)``: ``valid_*`` is world time (when the fact was
    true), ``recorded_at`` / ``superseded_at`` is system time (when we knew it). Open bounds are
    :data:`INF`.
    """

    entity_id: str
    attribute: str
    valid_from: int
    recorded_at: int
    value: str | None = None
    value_num: float | None = None
    episode_id: int | None = None
    status: FactStatus = FactStatus.ACTIVE
    confidence: float | None = None
    trust_level: int = 0
    valid_to: int = INF
    superseded_at: int = INF
    source: str | None = None
    id: int | None = None

    @property
    def is_open_valid(self) -> bool:
        return self.valid_to == INF

    @property
    def is_current(self) -> bool:
        """Current = not retired on the system axis (latest system version of its slot)."""
        return self.superseded_at == INF


@dataclass(slots=True)
class Episode:
    """An append-only event. NEVER destroyed by consolidation or forgetting; semantic memory is
    derived from episodes and can be rebuilt from them."""

    kind: str
    content: str
    occurred_at: int
    recorded_at: int
    external_id: str | None = None
    metadata: str | None = None  # raw JSON text; serialized/deserialized at the call boundary
    id: int | None = None


@dataclass(slots=True)
class AuditEntry:
    """A reasoning record. Every supersede / quarantine / forget writes one."""

    action: AuditAction
    reason: str
    at: int
    fact_id: int | None = None
    related_fact_id: int | None = None
    conflict_id: int | None = None
    actor: str = "system"
    id: int | None = None


@dataclass(slots=True)
class Conflict:
    """A row on the human/agent review surface, opened when a write cannot be safely auto-applied."""

    entity_id: str
    attribute: str
    label: str
    detail: str
    created_at: int
    incumbent_fact_id: int | None = None
    candidate_fact_id: int | None = None
    state: ConflictState = ConflictState.OPEN
    resolved_at: int = INF
    id: int | None = None


@dataclass(slots=True)
class FactDraft:
    """An extracted fact before embedding. ``extract`` produces these; ``to_candidates`` embeds the
    surface form to yield a :class:`CandidateFact`."""

    entity_id: str
    attribute: str
    value: str | None = None
    value_num: float | None = None
    confidence: float | None = None
    polarity: str = "affirm"  # 'affirm' | 'negate' (negate => a retraction)
    source: str | None = None
    surface_form: str | None = None  # the text that will be embedded
    occurred_at: int | None = None  # world-time hint for valid_from
    episode_id: int | None = None


@dataclass(slots=True)
class CandidateFact:
    """A fact ready to be reconciled into the store: a :class:`FactDraft` plus its embedding. This is
    the single write entry point consumed by ``conflict.ingest_fact``."""

    entity_id: str
    attribute: str
    embedding: Vector
    value: str | None = None
    value_num: float | None = None
    confidence: float | None = None
    trust_level: int = 0
    polarity: str = "affirm"
    source: str | None = None
    surface_form: str | None = None
    occurred_at: int | None = None
    episode_id: int | None = None


@dataclass(slots=True)
class ScoredFact:
    """A fact returned from retrieval, carrying its raw vector ``distance`` (cosine, lower = closer),
    derived ``similarity`` (``1 - distance``), and the ``composite`` rank score that ``recall``
    assigns (``None`` until ranked)."""

    fact: Fact
    distance: float
    similarity: float
    composite: float | None = None


# Re-exported convenience: the full set of names a caller is expected to import from here.
__all__ = [
    "INF",
    "DISPLAY_INF_ISO",
    "Vector",
    "NliLabel",
    "FactStatus",
    "AuditAction",
    "ConflictState",
    "Clock",
    "SystemClock",
    "Classifier",
    "ClassifierResult",
    "Embedder",
    "Fact",
    "Episode",
    "AuditEntry",
    "Conflict",
    "FactDraft",
    "CandidateFact",
    "ScoredFact",
]
