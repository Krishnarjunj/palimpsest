"""Deterministic store tests — the Phase-0 verification gate.

Covers the two invariants that matter most: (1) the vec0 path and the numpy fallback path return
identically ordered ids, and (2) embed → store → retrieve works for a single fact; plus the
bitemporal/status filtering, over-fetch-then-limit, and the audit/access/conflict surfaces.
"""

from __future__ import annotations

import numpy as np
import pytest

from conftest import vec0_available
from palimpsest.ports import (
    AuditAction,
    AuditEntry,
    Conflict,
    Fact,
    FactStatus,
)
from palimpsest.store import Store

# Well-separated 4-D unit-ish vectors give unambiguous, backend-independent ordering.
VECS_4D = {
    "a": [1.0, 0.0, 0.0, 0.0],
    "b": [0.9, 0.1, 0.0, 0.0],
    "c": [0.0, 1.0, 0.0, 0.0],
    "d": [0.0, 0.0, 1.0, 0.0],
}
QUERY_4D = [0.95, 0.05, 0.0, 0.0]


def _fact(eid: str, attr: str, val: str, *, vf: int = 0, rec: int = 0, **kw) -> Fact:
    return Fact(entity_id=eid, attribute=attr, valid_from=vf, recorded_at=rec, value=val, **kw)


def _populate_4d(store: Store) -> dict[str, int]:
    ids = {}
    for key in sorted(VECS_4D):
        ids[key] = store.add_fact(_fact(f"e:{key}", "attr", key), embedding=VECS_4D[key])
    return ids


# -- the two headline Phase-0 invariants -----------------------------------------------------------


def test_vec0_and_numpy_search_return_identical_order():
    if not vec0_available():
        pytest.skip("sqlite-vec extension not available in this environment")
    sv = Store(":memory:", dim=4, vec_enabled=True)
    sf = Store(":memory:", dim=4, vec_enabled=False)
    assert sv.vec_enabled is True and sf.vec_enabled is False
    _populate_4d(sv)
    _populate_4d(sf)
    rv = sv.search(QUERY_4D, limit=4)
    rf = sf.search(QUERY_4D, limit=4)
    assert [s.fact.id for s in rv] == [s.fact.id for s in rf]
    for a, b in zip(rv, rf, strict=True):
        assert a.distance == pytest.approx(b.distance, abs=1e-4)
    sv.close()
    sf.close()


def test_vec0_and_numpy_parity_at_k_boundary_with_tie():
    # The "identically ordered ids" invariant must also hold when limit < number_of_facts AND a
    # distance tie straddles the cutoff. Both backends break ties on fact_id, so the truncated result
    # must match exactly — this exercises the over-fetch boundary the limit==n parity test doesn't.
    if not vec0_available():
        pytest.skip("sqlite-vec extension not available in this environment")
    vecs = {
        "a": [1.0, 0.0, 0.0, 0.0],   # cosine dist 0.0
        "b": [0.6, 0.8, 0.0, 0.0],   # cosine dist 0.4
        "c": [0.6, 0.0, 0.8, 0.0],   # cosine dist 0.4  (ties with b — broken by id)
        "d": [0.0, 1.0, 0.0, 0.0],   # cosine dist 1.0
        "e": [0.0, 0.0, 1.0, 0.0],   # cosine dist 1.0  (ties with d — straddles the limit=4 cutoff)
    }
    query = [1.0, 0.0, 0.0, 0.0]
    sv = Store(":memory:", dim=4, vec_enabled=True)
    sf = Store(":memory:", dim=4, vec_enabled=False)
    for key in sorted(vecs):  # a..e get ids 1..5 in both stores
        sv.add_fact(_fact(f"e:{key}", "attr", key), embedding=vecs[key])
        sf.add_fact(_fact(f"e:{key}", "attr", key), embedding=vecs[key])
    for limit in (3, 4):
        rv = [s.fact.id for s in sv.search(query, limit=limit)]
        rf = [s.fact.id for s in sf.search(query, limit=limit)]
        assert rv == rf, f"backend disagreement at limit={limit}: {rv} != {rf}"
        assert len(rv) == limit
    sv.close()
    sf.close()


def test_embed_store_retrieve_one_fact(store, embedder):
    text = "alice lives in Paris"
    fid = store.add_fact(_fact("user:alice", "city", "Paris"), embedding=embedder.embed_query(text))
    res = store.search(embedder.embed_query(text), limit=1)
    assert len(res) == 1
    assert res[0].fact.id == fid
    assert res[0].fact.value == "Paris"
    assert res[0].distance == pytest.approx(0.0, abs=1e-6)
    assert res[0].similarity == pytest.approx(1.0, abs=1e-6)


# -- ranking / over-fetch --------------------------------------------------------------------------


def test_search_orders_by_distance(store4):
    _populate_4d(store4)
    order = [s.fact.value for s in store4.search(QUERY_4D, limit=4)]
    assert order == ["a", "b", "c", "d"]


def test_overfetch_then_limit_drops_filtered_rows(store4):
    # The two closest facts are superseded; with limit=2 we must still return two *active* facts,
    # namely the next-closest ones — proving the post-filter happens after the KNN over-fetch.
    ids = _populate_4d(store4)
    for key in ("a", "b"):
        store4.set_fact_fields(ids[key], status=FactStatus.SUPERSEDED, superseded_at=10)
    res = store4.search(QUERY_4D, limit=2)
    assert [s.fact.value for s in res] == ["c", "d"]
    assert all(s.fact.status is FactStatus.ACTIVE for s in res)


# -- bitemporal / status filtering -----------------------------------------------------------------


def test_status_filter_excludes_non_active_by_default(store4):
    active = store4.add_fact(_fact("e", "a", "active"), embedding=VECS_4D["a"])
    store4.add_fact(
        Fact(entity_id="e", attribute="a", valid_from=0, recorded_at=0, value="old",
             status=FactStatus.SUPERSEDED, superseded_at=5),
        embedding=VECS_4D["b"],
    )
    res = store4.search(QUERY_4D, limit=5)
    assert [s.fact.id for s in res] == [active]


def test_as_of_valid_filter(store4):
    store4.add_fact(_fact("e", "a", "future", vf=100), embedding=VECS_4D["a"])
    assert store4.search(VECS_4D["a"], limit=5, as_of_valid=50) == []
    assert len(store4.search(VECS_4D["a"], limit=5, as_of_valid=150)) == 1


def test_as_of_system_filter(store4):
    # Recorded at t=100, retired at t=200: visible to a system-time query in [100,200), not outside.
    store4.add_fact(
        Fact(entity_id="e", attribute="a", valid_from=0, recorded_at=100, value="x", superseded_at=200,
             status=FactStatus.ACTIVE),
        embedding=VECS_4D["a"],
    )
    assert len(store4.search(VECS_4D["a"], limit=5, as_of_system=150, statuses=())) == 1
    assert store4.search(VECS_4D["a"], limit=5, as_of_system=50, statuses=()) == []
    assert store4.search(VECS_4D["a"], limit=5, as_of_system=250, statuses=()) == []


def test_current_facts_for_slot_only_returns_open_active(store):
    store.add_fact(_fact("u", "city", "Paris"))
    store.add_fact(
        Fact(entity_id="u", attribute="city", valid_from=0, recorded_at=0, value="London",
             status=FactStatus.SUPERSEDED, superseded_at=5),
    )
    current = store.current_facts_for_slot("u", "city")
    assert [f.value for f in current] == ["Paris"]


# -- CRUD / audit / access / conflicts -------------------------------------------------------------


def test_set_fact_fields_roundtrip(store):
    fid = store.add_fact(_fact("u", "a", "v"))
    store.set_fact_fields(fid, value="v2", confidence=0.8, valid_to=42)
    got = store.get_fact(fid)
    assert got.value == "v2" and got.confidence == pytest.approx(0.8) and got.valid_to == 42


def test_set_fact_fields_rejects_unknown_column(store):
    fid = store.add_fact(_fact("u", "a", "v"))
    with pytest.raises(ValueError):
        store.set_fact_fields(fid, bogus="x")


def test_get_fact_missing_returns_none(store):
    assert store.get_fact(999) is None


def test_audit_roundtrip(store):
    fid = store.add_fact(_fact("u", "a", "v"))
    store.add_audit(AuditEntry(action=AuditAction.ASSERT, reason="created", at=1, fact_id=fid))
    entries = store.audit_for_fact(fid)
    assert len(entries) == 1 and entries[0].action is AuditAction.ASSERT and entries[0].reason == "created"


def test_bump_access(store):
    fid = store.add_fact(_fact("u", "a", "v"))
    assert store.access_for(fid) == (0, 0)
    store.bump_access(fid, at=111)
    store.bump_access(fid, at=222)
    assert store.access_for(fid) == (2, 222)


def test_conflicts_open_and_resolve(store):
    cid = store.add_conflict(
        Conflict(entity_id="u", attribute="a", label="contradiction", detail="d", created_at=1)
    )
    assert len(store.open_conflicts()) == 1
    store.resolve_conflict(cid, at=2)
    assert store.open_conflicts() == []


def test_tx_rollback_is_atomic(store):
    fid = store.add_fact(_fact("u", "a", "v"))
    before = len(store.all_facts())
    with pytest.raises(RuntimeError), store.tx():
        store.add_fact(_fact("u", "b", "w"))
        raise RuntimeError("boom")
    assert len(store.all_facts()) == before
    assert store.get_fact(fid) is not None


def test_check_constraint_rejects_inverted_validity(store):
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError):
        store.add_fact(
            Fact(entity_id="u", attribute="a", valid_from=100, recorded_at=0, value="x", valid_to=50)
        )


def test_embedding_dim_mismatch_raises(store):
    with pytest.raises(ValueError):
        store.add_fact(_fact("u", "a", "v"), embedding=np.zeros(3, dtype=np.float32))


def test_invalid_dim_raises():
    with pytest.raises(ValueError):
        Store(":memory:", dim=0)


# -- episodes --------------------------------------------------------------------------------------


def test_episode_lifecycle(store):
    from palimpsest.ports import Episode

    eid = store.add_episode(
        Episode(kind="message", content="alice moved to Berlin", occurred_at=10, recorded_at=11,
                external_id="msg-1", metadata='{"role":"user"}')
    )
    got = store.get_episode(eid)
    assert got is not None and got.content == "alice moved to Berlin" and got.external_id == "msg-1"
    assert [e.id for e in store.unprocessed_episodes()] == [eid]
    store.mark_episode_processed(eid)
    assert store.unprocessed_episodes() == []


def test_unprocessed_episodes_respects_limit(store):
    from palimpsest.ports import Episode

    for i in range(3):
        store.add_episode(Episode(kind="m", content=f"c{i}", occurred_at=i, recorded_at=i))
    assert len(store.unprocessed_episodes(limit=2)) == 2


def test_all_facts_filter_by_status(store):
    store.add_fact(_fact("u", "a", "v1"))
    store.add_fact(Fact(entity_id="u", attribute="b", valid_from=0, recorded_at=0, value="v2",
                        status=FactStatus.ARCHIVED))
    assert len(store.all_facts()) == 2
    assert [f.value for f in store.all_facts(statuses=[FactStatus.ARCHIVED])] == ["v2"]


# -- file-backed store (WAL path + reopen) ---------------------------------------------------------


def test_file_backed_store_persists(tmp_path):
    db = str(tmp_path / "mem.db")
    s1 = Store(db, dim=4, vec_enabled=False)
    fid = s1.add_fact(_fact("u", "a", "persisted"), embedding=VECS_4D["a"])
    s1.close()
    s2 = Store(db, dim=4, vec_enabled=False)
    assert s2.get_fact(fid).value == "persisted"
    assert [r.fact.id for r in s2.search(VECS_4D["a"], limit=1)] == [fid]
    s2.close()


def test_store_context_manager_closes(tmp_path):
    db = str(tmp_path / "ctx.db")
    with Store(db, dim=4, vec_enabled=False) as s:
        s.add_fact(_fact("u", "a", "v"))
    # reopening proves the first handle committed and released cleanly
    with Store(db, dim=4, vec_enabled=False) as s2:
        assert len(s2.all_facts()) == 1
