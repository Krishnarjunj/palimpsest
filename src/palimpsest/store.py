"""SQLite + sqlite-vec storage — the source of truth.

Canonical data lives in normal tables (NULL-tolerant, full SQL). The ``vec0`` virtual table is kept
lean and synced inside one transaction. Retrieval is KNN-in-a-CTE then a rich bitemporal/status JOIN
to ``facts`` (over-fetching k, because post-filtering drops rows), ordered ``distance, id``.

This module is intentionally policy-free: it moves rows and runs queries. Business decisions
(supersession, decay, conflict resolution) live in ``versioning`` / ``conflict`` / ``forget``.

Implemented incrementally; this revision is the contract stub.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager

from .ports import (
    INF,
    AuditEntry,
    Conflict,
    Episode,
    Fact,
    FactStatus,
    ScoredFact,
    Vector,
)

DEFAULT_NAMESPACE = 0


class Store:
    """A single-file (or in-memory) bitemporal fact store.

    Parameters
    ----------
    path:
        SQLite path, or ``":memory:"``.
    dim:
        Embedding dimensionality; the ``vec0`` table is created as ``FLOAT[dim]``. Must match the
        active :class:`~palimpsest.ports.Embedder` (enforced via ``embed.assert_compatible``).
    vec_enabled:
        Force the sqlite-vec extension on/off. ``None`` => auto-detect, falling back to a numpy
        brute-force cosine search when ``enable_load_extension`` is unavailable. Both paths return
        identically ordered ids.
    """

    def __init__(
        self,
        path: str = ":memory:",
        *,
        dim: int,
        namespace_id: int = DEFAULT_NAMESPACE,
        vec_enabled: bool | None = None,
    ) -> None:
        raise NotImplementedError

    @property
    def vec_enabled(self) -> bool:
        raise NotImplementedError

    def bootstrap(self) -> None:
        """Create tables, indexes, and the ``vec0`` virtual table if absent; record schema version."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self) -> Store:
        raise NotImplementedError

    def __exit__(self, *exc: object) -> None:
        raise NotImplementedError

    @contextmanager
    def tx(self) -> Iterator[None]:
        """Atomic unit of work; ``facts`` and ``vec_facts`` move together (no FK between them)."""
        raise NotImplementedError
        yield  # pragma: no cover

    # -- episodes (append-only) --------------------------------------------------------------------

    def add_episode(self, episode: Episode) -> int:
        raise NotImplementedError

    def get_episode(self, episode_id: int) -> Episode | None:
        raise NotImplementedError

    def unprocessed_episodes(self, limit: int | None = None) -> list[Episode]:
        raise NotImplementedError

    def mark_episode_processed(self, episode_id: int) -> None:
        raise NotImplementedError

    # -- facts -------------------------------------------------------------------------------------

    def add_fact(self, fact: Fact, embedding: Vector | None = None) -> int:
        """Insert a fact (and its embedding row, if given) atomically; return the new id."""
        raise NotImplementedError

    def get_fact(self, fact_id: int) -> Fact | None:
        raise NotImplementedError

    def set_fact_fields(self, fact_id: int, **fields: object) -> None:
        """Update scalar columns on a fact row (status / superseded_at / valid_to / …)."""
        raise NotImplementedError

    def current_facts_for_slot(self, entity_id: str, attribute: str) -> list[Fact]:
        """Active, system-current facts for an (entity, attribute) slot (the supersession targets)."""
        raise NotImplementedError

    def all_facts(self, statuses: Sequence[FactStatus] | None = None) -> list[Fact]:
        raise NotImplementedError

    def search(
        self,
        query_embedding: Vector,
        *,
        limit: int = 5,
        overfetch: int = 4,
        as_of_valid: int | None = None,
        as_of_system: int | None = None,
        statuses: Sequence[FactStatus] = (FactStatus.ACTIVE,),
        entity_id: str | None = None,
        namespace_id: int = DEFAULT_NAMESPACE,
    ) -> list[ScoredFact]:
        """KNN over ``vec0`` (MATCH + k + equality namespace only) JOINed to ``facts`` for the
        bitemporal/status filter, ordered ``distance, id``, truncated to ``limit`` after over-fetch.

        ``as_of_valid`` applies ``valid_from <= as_of < valid_to``; ``as_of_system`` applies the
        analogous system-time filter. Both use the :data:`~palimpsest.ports.INF` sentinel, never NULL.
        """
        raise NotImplementedError

    # -- audit / conflicts / access ----------------------------------------------------------------

    def add_audit(self, entry: AuditEntry) -> int:
        raise NotImplementedError

    def audit_for_fact(self, fact_id: int) -> list[AuditEntry]:
        raise NotImplementedError

    def add_conflict(self, conflict: Conflict) -> int:
        raise NotImplementedError

    def open_conflicts(self, entity_id: str | None = None, attribute: str | None = None) -> list[Conflict]:
        raise NotImplementedError

    def resolve_conflict(self, conflict_id: int, at: int) -> None:
        raise NotImplementedError

    def bump_access(self, fact_id: int, at: int) -> None:
        """Increment access_count and set last_accessed_at (drives decay's 'unaccessed' rule)."""
        raise NotImplementedError

    def access_for(self, fact_id: int) -> tuple[int, int]:
        """Return ``(access_count, last_accessed_at)`` for a fact (zeros if never accessed)."""
        raise NotImplementedError


__all__ = ["Store", "DEFAULT_NAMESPACE", "INF"]
