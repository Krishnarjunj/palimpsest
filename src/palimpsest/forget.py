"""Policy-driven forgetting: decay, archive, restore, purge, redact.

Forgetting is reversible by default. ``run_decay`` soft-deletes (archives) facts that are
long-superseded, low-confidence-and-unaccessed past an age, or past an explicit TTL. ``dry_run`` is
the default; hard purge is opt-in. **Invariant:** decay never touches ``episodes`` — semantic memory
is derived and rebuildable, episodic memory is sacred. Age comparisons are ``>=`` against pinned
boundaries for determinism.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .ports import Clock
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


def run_decay(
    store: Store,
    policy: DecayPolicy = _DEFAULT_DECAY_POLICY,
    *,
    clock: Clock,
    dry_run: bool = True,
) -> DecayReport:
    """Scan facts and archive those matching the policy. Never deletes ``episodes``."""
    raise NotImplementedError


def archive(store: Store, fact_id: int, *, clock: Clock, reason: str) -> None:
    """Soft-delete: set ``status = archived`` and write an audit record. Reversible via :func:`restore`."""
    raise NotImplementedError


def restore(store: Store, fact_id: int, *, clock: Clock, reason: str = "manual restore") -> None:
    raise NotImplementedError


def purge(store: Store, fact_id: int, *, clock: Clock, reason: str) -> None:
    """Hard delete (irreversible). Caller must have opted in via ``DecayPolicy.allow_hard_purge``."""
    raise NotImplementedError


def redact(store: Store, *, entity_id: str, clock: Clock, reason: str = "right-to-be-forgotten") -> int:
    """Right-to-be-forgotten: purge all facts for an entity. Returns the number of rows removed."""
    raise NotImplementedError


__all__ = ["DecayPolicy", "DecayReport", "run_decay", "archive", "restore", "purge", "redact"]
