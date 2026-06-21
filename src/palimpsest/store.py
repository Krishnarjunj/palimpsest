"""SQLite + sqlite-vec storage — the source of truth.

Canonical data lives in normal tables (NULL-tolerant, full SQL). Embeddings live in a lean ``vec0``
virtual table when the sqlite-vec extension is available, or a normal ``vec_fallback`` table with a
numpy brute-force cosine search when it is not. **Both paths return identically ordered ids** —
ordered ``(distance, fact_id)`` — which is the invariant the Phase-0 parity test pins.

Retrieval is two-stage: a KNN over the embedding table (the ``vec0`` query uses only ``MATCH`` + ``k`` +
equality ``namespace_id``) yields candidate ``(fact_id, distance)`` pairs ordered ``distance, id``; those
ids are then loaded from ``facts`` in a single batched lookup and each is passed through a
bitemporal/status filter, over-fetching ``k`` (post-filtering drops rows) and truncating to ``limit``.

This module is intentionally policy-free: it moves rows and runs queries. Business decisions
(supersession, decay, conflict resolution) live in ``versioning`` / ``conflict`` / ``forget``.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import numpy as np

from .ports import (
    INF,
    AuditAction,
    AuditEntry,
    Conflict,
    ConflictState,
    Episode,
    Fact,
    FactStatus,
    ScoredFact,
    Vector,
)

DEFAULT_NAMESPACE = 0
SCHEMA_VERSION = 1


def _serialize_f32(vec: Vector) -> bytes:
    """Pack a vector as little-endian float32 bytes — the wire format ``vec0`` expects and the
    fallback table stores, so both code paths read identical bytes back."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"embedding must be 1-D, got shape {arr.shape}")
    return arr.tobytes()


def _deserialize_f32(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


class Store:
    """A single-file (or in-memory) bitemporal fact store.

    Parameters
    ----------
    path:
        SQLite path, or ``":memory:"``.
    dim:
        Embedding dimensionality; the ``vec0`` table is created as ``FLOAT[dim]``. Must match the
        active :class:`~palimpsest.ports.Embedder` (enforce via ``embed.assert_compatible``).
    namespace_id:
        Partition key written into the embedding rows. Single-tenant default is ``0``.
    vec_enabled:
        Force the sqlite-vec extension on/off. ``None`` => auto-detect, falling back to numpy
        brute-force cosine when ``enable_load_extension`` is unavailable.
    """

    def __init__(
        self,
        path: str = ":memory:",
        *,
        dim: int,
        namespace_id: int = DEFAULT_NAMESPACE,
        vec_enabled: bool | None = None,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._path = path
        self._dim = dim
        self._namespace_id = namespace_id
        self._depth = 0
        self._conn = sqlite3.connect(path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._vec_enabled = self._init_extension(vec_enabled)
        self._configure_pragmas()
        self.bootstrap()

    # -- lifecycle ---------------------------------------------------------------------------------

    def _init_extension(self, requested: bool | None) -> bool:
        if requested is False:
            return False
        try:
            import sqlite_vec

            self._conn.enable_load_extension(True)
            sqlite_vec.load(self._conn)
            self._conn.enable_load_extension(False)
            self._conn.execute("SELECT vec_version()").fetchone()
            return True
        except Exception:
            if requested is True:
                raise
            return False

    def _configure_pragmas(self) -> None:
        cur = self._conn
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute("PRAGMA busy_timeout=5000")
        if self._path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def vec_enabled(self) -> bool:
        return self._vec_enabled

    def bootstrap(self) -> None:
        """Create tables, indexes, and the embedding store if absent; record the schema version."""
        c = self._conn
        c.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

            CREATE TABLE IF NOT EXISTS episodes (
              id INTEGER PRIMARY KEY, external_id TEXT UNIQUE, kind TEXT NOT NULL,
              content TEXT NOT NULL, metadata TEXT,
              occurred_at INTEGER NOT NULL, recorded_at INTEGER NOT NULL,
              processed INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS facts (
              id INTEGER PRIMARY KEY, entity_id TEXT NOT NULL, attribute TEXT NOT NULL,
              value TEXT, value_num REAL, episode_id INTEGER REFERENCES episodes(id),
              status TEXT NOT NULL DEFAULT 'active',
              confidence REAL, trust_level INTEGER NOT NULL DEFAULT 0,
              valid_from INTEGER NOT NULL, valid_to INTEGER NOT NULL DEFAULT {INF},
              recorded_at INTEGER NOT NULL, superseded_at INTEGER NOT NULL DEFAULT {INF},
              source TEXT,
              CHECK (valid_from < valid_to), CHECK (recorded_at <= superseded_at)
            );

            CREATE TABLE IF NOT EXISTS audit_log (
              id INTEGER PRIMARY KEY, action TEXT NOT NULL, fact_id INTEGER, related_fact_id INTEGER,
              conflict_id INTEGER, reason TEXT NOT NULL, actor TEXT NOT NULL DEFAULT 'system',
              at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS conflicts (
              id INTEGER PRIMARY KEY, entity_id TEXT NOT NULL, attribute TEXT NOT NULL,
              incumbent_fact_id INTEGER, candidate_fact_id INTEGER,
              label TEXT NOT NULL, detail TEXT NOT NULL,
              state TEXT NOT NULL DEFAULT 'open',
              created_at INTEGER NOT NULL, resolved_at INTEGER NOT NULL DEFAULT {INF}
            );

            CREATE TABLE IF NOT EXISTS fact_access (
              fact_id INTEGER PRIMARY KEY, access_count INTEGER NOT NULL DEFAULT 0,
              last_accessed_at INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS ix_facts_entity_attr ON facts(entity_id, attribute, valid_from);
            CREATE INDEX IF NOT EXISTS ix_facts_valid       ON facts(valid_from, valid_to);
            CREATE INDEX IF NOT EXISTS ix_facts_system      ON facts(recorded_at, superseded_at);
            CREATE INDEX IF NOT EXISTS ix_facts_current     ON facts(entity_id, attribute) WHERE superseded_at = {INF};
            CREATE INDEX IF NOT EXISTS ix_conflicts_open    ON conflicts(entity_id, attribute) WHERE resolved_at = {INF};
            """
        )
        if self._vec_enabled:
            c.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_facts USING vec0("
                f"fact_id INTEGER PRIMARY KEY, embedding FLOAT[{self._dim}] DISTANCE_METRIC=cosine, "
                f"namespace_id INTEGER PARTITION KEY, valid_from INTEGER, valid_to INTEGER)"
            )
        else:
            c.execute(
                "CREATE TABLE IF NOT EXISTS vec_fallback ("
                "fact_id INTEGER PRIMARY KEY, embedding BLOB NOT NULL, namespace_id INTEGER NOT NULL, "
                "valid_from INTEGER NOT NULL, valid_to INTEGER NOT NULL)"
            )
        c.execute(
            "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
            "ON CONFLICT(key) DO NOTHING",
            (str(SCHEMA_VERSION),),
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def tx(self) -> Iterator[None]:
        """Re-entrant atomic unit of work; ``facts`` and the embedding row move together."""
        self._depth += 1
        if self._depth == 1:
            self._conn.execute("BEGIN")
        try:
            yield
        except Exception:
            if self._depth == 1:
                self._conn.execute("ROLLBACK")
            raise
        else:
            if self._depth == 1:
                self._conn.execute("COMMIT")
        finally:
            self._depth -= 1

    # -- episodes (append-only) --------------------------------------------------------------------

    def add_episode(self, episode: Episode) -> int:
        cur = self._conn.execute(
            "INSERT INTO episodes(external_id, kind, content, metadata, occurred_at, recorded_at) "
            "VALUES(?,?,?,?,?,?)",
            (
                episode.external_id,
                episode.kind,
                episode.content,
                episode.metadata,
                episode.occurred_at,
                episode.recorded_at,
            ),
        )
        episode.id = int(cur.lastrowid)
        return episode.id

    def get_episode(self, episode_id: int) -> Episode | None:
        row = self._conn.execute("SELECT * FROM episodes WHERE id=?", (episode_id,)).fetchone()
        return _row_to_episode(row) if row else None

    def unprocessed_episodes(self, limit: int | None = None) -> list[Episode]:
        sql = "SELECT * FROM episodes WHERE processed=0 ORDER BY id"
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        return [_row_to_episode(r) for r in self._conn.execute(sql).fetchall()]

    def mark_episode_processed(self, episode_id: int) -> None:
        self._conn.execute("UPDATE episodes SET processed=1 WHERE id=?", (episode_id,))

    # -- facts -------------------------------------------------------------------------------------

    def add_fact(self, fact: Fact, embedding: Vector | None = None) -> int:
        """Insert a fact and (if given) its embedding row, atomically; set and return ``fact.id``."""
        with self.tx():
            cur = self._conn.execute(
                "INSERT INTO facts(entity_id, attribute, value, value_num, episode_id, status, "
                "confidence, trust_level, valid_from, valid_to, recorded_at, superseded_at, source) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    fact.entity_id,
                    fact.attribute,
                    fact.value,
                    fact.value_num,
                    fact.episode_id,
                    str(fact.status),
                    fact.confidence,
                    fact.trust_level,
                    fact.valid_from,
                    fact.valid_to,
                    fact.recorded_at,
                    fact.superseded_at,
                    fact.source,
                ),
            )
            fact.id = int(cur.lastrowid)
            if embedding is not None:
                self._insert_embedding(fact.id, embedding, fact.valid_from, fact.valid_to)
        return fact.id

    def _insert_embedding(self, fact_id: int, embedding: Vector, valid_from: int, valid_to: int) -> None:
        arr = np.asarray(embedding, dtype=np.float32)
        if arr.shape != (self._dim,):
            raise ValueError(f"embedding dim {arr.shape} != store dim ({self._dim},)")
        blob = arr.tobytes()
        if self._vec_enabled:
            self._conn.execute(
                "INSERT INTO vec_facts(fact_id, embedding, namespace_id, valid_from, valid_to) "
                "VALUES(?,?,?,?,?)",
                (fact_id, blob, self._namespace_id, valid_from, valid_to),
            )
        else:
            self._conn.execute(
                "INSERT INTO vec_fallback(fact_id, embedding, namespace_id, valid_from, valid_to) "
                "VALUES(?,?,?,?,?)",
                (fact_id, blob, self._namespace_id, valid_from, valid_to),
            )

    def get_fact(self, fact_id: int) -> Fact | None:
        row = self._conn.execute("SELECT * FROM facts WHERE id=?", (fact_id,)).fetchone()
        return _row_to_fact(row) if row else None

    def set_fact_fields(self, fact_id: int, **fields: object) -> None:
        if not fields:
            return
        allowed = {
            "entity_id", "attribute", "value", "value_num", "episode_id", "status",
            "confidence", "trust_level", "valid_from", "valid_to", "recorded_at",
            "superseded_at", "source",
        }
        bad = set(fields) - allowed
        if bad:
            raise ValueError(f"cannot set unknown fact columns: {sorted(bad)}")
        cols = ", ".join(f"{k}=?" for k in fields)
        vals = [str(v) if isinstance(v, FactStatus) else v for v in fields.values()]
        self._conn.execute(f"UPDATE facts SET {cols} WHERE id=?", (*vals, fact_id))

    def current_facts_for_slot(self, entity_id: str, attribute: str) -> list[Fact]:
        rows = self._conn.execute(
            "SELECT * FROM facts WHERE entity_id=? AND attribute=? AND status=? AND superseded_at=? "
            "ORDER BY id",
            (entity_id, attribute, str(FactStatus.ACTIVE), INF),
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    def facts_for_slot(self, entity_id: str, attribute: str) -> list[Fact]:
        """Every version of a slot (any status), ordered ``valid_from, recorded_at, id`` — the
        substrate for ``versioning`` timeline / current / as_of time-travel reads."""
        rows = self._conn.execute(
            "SELECT * FROM facts WHERE entity_id=? AND attribute=? ORDER BY valid_from, recorded_at, id",
            (entity_id, attribute),
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    def all_facts(self, statuses: Sequence[FactStatus] | None = None) -> list[Fact]:
        if statuses:
            placeholders = ",".join("?" for _ in statuses)
            rows = self._conn.execute(
                f"SELECT * FROM facts WHERE status IN ({placeholders}) ORDER BY id",
                tuple(str(s) for s in statuses),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM facts ORDER BY id").fetchall()
        return [_row_to_fact(r) for r in rows]

    def facts_for_entity(self, entity_id: str) -> list[Fact]:
        """Every fact (any status) for an entity, ordered by id — the substrate for redaction."""
        rows = self._conn.execute(
            "SELECT * FROM facts WHERE entity_id=? ORDER BY id", (entity_id,)
        ).fetchall()
        return [_row_to_fact(r) for r in rows]

    def delete_fact(self, fact_id: int) -> bool:
        """Hard-delete a fact with its embedding and access rows (irreversible) — the opt-in
        destructive path used only by ``forget.purge`` / ``forget.redact``. Returns whether a row went.
        The ``audit_log`` is intentionally left intact: the reasoning record outlives the fact."""
        with self.tx():
            cur = self._conn.execute("DELETE FROM facts WHERE id=?", (fact_id,))
            vec_table = "vec_facts" if self._vec_enabled else "vec_fallback"
            self._conn.execute(f"DELETE FROM {vec_table} WHERE fact_id=?", (fact_id,))
            self._conn.execute("DELETE FROM fact_access WHERE fact_id=?", (fact_id,))
        return cur.rowcount > 0

    # -- retrieval ---------------------------------------------------------------------------------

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
        namespace_id: int | None = None,
    ) -> list[ScoredFact]:
        """KNN then bitemporal/status filter. The two backends return identically ordered ids."""
        ns = self._namespace_id if namespace_id is None else namespace_id
        k_vec = max(1, limit) * max(1, overfetch)
        candidates = (
            self._knn_vec(query_embedding, k_vec, ns)
            if self._vec_enabled
            else self._knn_numpy(query_embedding, k_vec, ns)
        )
        # Load the KNN candidates from `facts` in one batched query (not an N+1 per-id loop), then walk
        # them in KNN order applying the bitemporal/status filter and truncating at `limit`.
        facts = self._facts_by_ids([fid for fid, _ in candidates])
        scored: list[ScoredFact] = []
        for fact_id, distance in candidates:
            fact = facts.get(fact_id)
            if fact is None or not _passes_filter(fact, statuses, as_of_valid, as_of_system, entity_id):
                continue
            scored.append(ScoredFact(fact=fact, distance=distance, similarity=1.0 - distance))
            if len(scored) >= limit:
                break
        return scored

    def _facts_by_ids(self, ids: Sequence[int]) -> dict[int, Fact]:
        """Batch-load facts by id in a single query, returned as an ``{id: Fact}`` map. Avoids the N+1
        ``get_fact`` pattern in :meth:`search`; the caller preserves the KNN ordering itself."""
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        rows = self._conn.execute(
            f"SELECT * FROM facts WHERE id IN ({placeholders})", tuple(ids)
        ).fetchall()
        return {int(r["id"]): _row_to_fact(r) for r in rows}

    def _knn_vec(self, query_embedding: Vector, k: int, ns: int) -> list[tuple[int, float]]:
        blob = _serialize_f32(query_embedding)
        rows = self._conn.execute(
            f"SELECT fact_id, distance FROM vec_facts "
            f"WHERE embedding MATCH ? AND k = {int(k)} AND namespace_id = ? "
            f"ORDER BY distance",
            (blob, ns),
        ).fetchall()
        # Stable tiebreak on fact_id to match the fallback's deterministic ordering.
        return sorted(((int(r["fact_id"]), float(r["distance"])) for r in rows), key=lambda t: (t[1], t[0]))

    def _knn_numpy(self, query_embedding: Vector, k: int, ns: int) -> list[tuple[int, float]]:
        rows = self._conn.execute(
            "SELECT fact_id, embedding FROM vec_fallback WHERE namespace_id=?", (ns,)
        ).fetchall()
        if not rows:
            return []
        q = np.asarray(query_embedding, dtype=np.float32)
        qn = float(np.linalg.norm(q)) or 1.0
        scored: list[tuple[int, float]] = []
        for r in rows:
            v = _deserialize_f32(r["embedding"])
            vn = float(np.linalg.norm(v)) or 1.0
            cos = float(np.dot(q, v)) / (qn * vn)
            scored.append((int(r["fact_id"]), 1.0 - cos))
        scored.sort(key=lambda t: (t[1], t[0]))
        return scored[:k]

    # -- audit / conflicts / access ----------------------------------------------------------------

    def add_audit(self, entry: AuditEntry) -> int:
        cur = self._conn.execute(
            "INSERT INTO audit_log(action, fact_id, related_fact_id, conflict_id, reason, actor, at) "
            "VALUES(?,?,?,?,?,?,?)",
            (
                str(entry.action),
                entry.fact_id,
                entry.related_fact_id,
                entry.conflict_id,
                entry.reason,
                entry.actor,
                entry.at,
            ),
        )
        entry.id = int(cur.lastrowid)
        return entry.id

    def audit_for_fact(self, fact_id: int) -> list[AuditEntry]:
        rows = self._conn.execute(
            "SELECT * FROM audit_log WHERE fact_id=? OR related_fact_id=? ORDER BY id",
            (fact_id, fact_id),
        ).fetchall()
        return [_row_to_audit(r) for r in rows]

    def add_conflict(self, conflict: Conflict) -> int:
        cur = self._conn.execute(
            "INSERT INTO conflicts(entity_id, attribute, incumbent_fact_id, candidate_fact_id, "
            "label, detail, state, created_at, resolved_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (
                conflict.entity_id,
                conflict.attribute,
                conflict.incumbent_fact_id,
                conflict.candidate_fact_id,
                conflict.label,
                conflict.detail,
                str(conflict.state),
                conflict.created_at,
                conflict.resolved_at,
            ),
        )
        conflict.id = int(cur.lastrowid)
        return conflict.id

    def open_conflicts(self, entity_id: str | None = None, attribute: str | None = None) -> list[Conflict]:
        sql = "SELECT * FROM conflicts WHERE resolved_at=?"
        params: list[object] = [INF]
        if entity_id is not None:
            sql += " AND entity_id=?"
            params.append(entity_id)
        if attribute is not None:
            sql += " AND attribute=?"
            params.append(attribute)
        sql += " ORDER BY id"
        return [_row_to_conflict(r) for r in self._conn.execute(sql, tuple(params)).fetchall()]

    def get_conflict(self, conflict_id: int) -> Conflict | None:
        row = self._conn.execute("SELECT * FROM conflicts WHERE id=?", (conflict_id,)).fetchone()
        return _row_to_conflict(row) if row else None

    def resolve_conflict(self, conflict_id: int, at: int) -> None:
        self._conn.execute(
            "UPDATE conflicts SET state=?, resolved_at=? WHERE id=?",
            (str(ConflictState.RESOLVED), at, conflict_id),
        )

    def bump_access(self, fact_id: int, at: int) -> None:
        self._conn.execute(
            "INSERT INTO fact_access(fact_id, access_count, last_accessed_at) VALUES(?,1,?) "
            "ON CONFLICT(fact_id) DO UPDATE SET "
            "access_count=access_count+1, last_accessed_at=excluded.last_accessed_at",
            (fact_id, at),
        )

    def access_for(self, fact_id: int) -> tuple[int, int]:
        row = self._conn.execute(
            "SELECT access_count, last_accessed_at FROM fact_access WHERE fact_id=?", (fact_id,)
        ).fetchone()
        return (0, 0) if row is None else (int(row["access_count"]), int(row["last_accessed_at"]))


# --------------------------------------------------------------------------------------------------
# Row mappers + filter (module-level, pure)
# --------------------------------------------------------------------------------------------------


def _row_to_fact(row: sqlite3.Row) -> Fact:
    return Fact(
        id=int(row["id"]),
        entity_id=row["entity_id"],
        attribute=row["attribute"],
        value=row["value"],
        value_num=row["value_num"],
        episode_id=row["episode_id"],
        status=FactStatus(row["status"]),
        confidence=row["confidence"],
        trust_level=int(row["trust_level"]),
        valid_from=int(row["valid_from"]),
        valid_to=int(row["valid_to"]),
        recorded_at=int(row["recorded_at"]),
        superseded_at=int(row["superseded_at"]),
        source=row["source"],
    )


def _row_to_episode(row: sqlite3.Row) -> Episode:
    return Episode(
        id=int(row["id"]),
        external_id=row["external_id"],
        kind=row["kind"],
        content=row["content"],
        metadata=row["metadata"],
        occurred_at=int(row["occurred_at"]),
        recorded_at=int(row["recorded_at"]),
    )


def _row_to_audit(row: sqlite3.Row) -> AuditEntry:
    return AuditEntry(
        id=int(row["id"]),
        action=AuditAction(row["action"]),
        fact_id=row["fact_id"],
        related_fact_id=row["related_fact_id"],
        conflict_id=row["conflict_id"],
        reason=row["reason"],
        actor=row["actor"],
        at=int(row["at"]),
    )


def _row_to_conflict(row: sqlite3.Row) -> Conflict:
    return Conflict(
        id=int(row["id"]),
        entity_id=row["entity_id"],
        attribute=row["attribute"],
        incumbent_fact_id=row["incumbent_fact_id"],
        candidate_fact_id=row["candidate_fact_id"],
        label=row["label"],
        detail=row["detail"],
        state=ConflictState(row["state"]),
        created_at=int(row["created_at"]),
        resolved_at=int(row["resolved_at"]),
    )


def _passes_filter(
    fact: Fact,
    statuses: Sequence[FactStatus],
    as_of_valid: int | None,
    as_of_system: int | None,
    entity_id: str | None,
) -> bool:
    if statuses and fact.status not in statuses:
        return False
    if entity_id is not None and fact.entity_id != entity_id:
        return False
    if as_of_valid is not None and not (fact.valid_from <= as_of_valid < fact.valid_to):
        return False
    if as_of_system is None:
        return True
    return fact.recorded_at <= as_of_system < fact.superseded_at


__all__ = ["Store", "DEFAULT_NAMESPACE", "SCHEMA_VERSION"]
