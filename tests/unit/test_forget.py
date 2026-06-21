"""Forgetting — exact-assertion tests for decay / archive / restore / purge / redact, covering the
Phase-3 done-criteria: changed→retired→still-in-history, restore, bounded-under-churn, and the
inviolable "decay never touches episodes" rule."""

from __future__ import annotations

from palimpsest import forget
from palimpsest import versioning as V
from palimpsest.forget import DecayPolicy
from palimpsest.ports import AuditAction, Episode, Fact, FactStatus

_DAY_MS = 86_400_000


def _clk(t):
    from fakes import FixedClock

    return FixedClock(t)


def test_purge_missing_fact_raises(store, clock):
    # The audit log is a selling point ("the reasoning record outlives the fact"); it must never record
    # a purge that did not happen. Purging a non-existent fact raises (like archive/restore) — no row.
    import pytest

    with pytest.raises(ValueError):
        forget.purge(store, 9999, clock=clock, reason="no such fact")
    assert store.audit_for_fact(9999) == []


def _assert(store, embedder, clock, value, *, attribute="lives_in", entity="u", confidence=None):
    emb = embedder.embed_documents([f"{entity} {attribute} {value}"])[0]
    return V.assert_fact(
        store, entity_id=entity, attribute=attribute, value=value, confidence=confidence,
        embedding=emb, clock=clock,
    )


def _supersede(store, embedder, clock, old_id, value, *, attribute="lives_in", entity="u"):
    emb = embedder.embed_documents([f"{entity} {attribute} {value}"])[0]
    return V.supersede(
        store, old_id,
        Fact(entity_id=entity, attribute=attribute, valid_from=clock.now_ms(), recorded_at=0, value=value),
        embedding=emb, clock=clock, reason="moved",
    )


# -- archive / restore -----------------------------------------------------------------------------


def test_archive_drops_from_current_but_keeps_history(store, embedder, clock):
    f = _assert(store, embedder, clock, "Paris")
    forget.archive(store, f.id, clock=clock, reason="manual")
    assert store.get_fact(f.id).status is FactStatus.ARCHIVED
    assert V.current(store, "u", "lives_in") == []                       # gone from the live belief
    assert [x.value for x in V.timeline(store, "u", "lives_in")] == ["Paris"]  # still retrievable


def test_restore_active_fact_round_trips(store, embedder, clock):
    f = _assert(store, embedder, clock, "Paris")
    forget.archive(store, f.id, clock=clock, reason="manual")
    forget.restore(store, f.id, clock=clock)
    assert store.get_fact(f.id).status is FactStatus.ACTIVE
    assert [x.value for x in V.current(store, "u", "lives_in")] == ["Paris"]
    actions = [e.action for e in store.audit_for_fact(f.id)]
    assert AuditAction.ARCHIVE in actions and AuditAction.RESTORE in actions


def test_restore_superseded_fact_returns_to_superseded(store, embedder, clock):
    old = _assert(store, embedder, clock, "Paris")
    _supersede(store, embedder, clock, old.id, "London")
    forget.archive(store, old.id, clock=clock, reason="superseded")
    forget.restore(store, old.id, clock=clock)
    assert store.get_fact(old.id).status is FactStatus.SUPERSEDED        # not resurrected as a 2nd belief
    assert [f.value for f in V.current(store, "u", "lives_in")] == ["London"]


def test_changed_then_retired_still_in_history(store, embedder, clock):
    old = _assert(store, embedder, clock, "Paris")
    _supersede(store, embedder, clock, old.id, "London")
    forget.archive(store, old.id, clock=clock, reason="superseded_grace")
    assert [f.value for f in V.timeline(store, "u", "lives_in")] == ["Paris", "London"]
    assert [f.value for f in V.current(store, "u", "lives_in")] == ["London"]


# -- run_decay -------------------------------------------------------------------------------------


def test_decay_dry_run_lists_without_mutating(store, embedder, clock):
    old = _assert(store, embedder, clock, "Paris")
    _supersede(store, embedder, clock, old.id, "London")
    later = _clk(clock.now_ms() + 100 * _DAY_MS)
    report = forget.run_decay(store, DecayPolicy(superseded_grace_days=90), clock=later)  # dry_run default
    assert report.dry_run and old.id in report.archived_ids
    assert store.get_fact(old.id).status is FactStatus.SUPERSEDED        # untouched in dry run


def test_decay_archives_long_superseded(store, embedder, clock):
    old = _assert(store, embedder, clock, "Paris")
    _supersede(store, embedder, clock, old.id, "London")
    later = _clk(clock.now_ms() + 100 * _DAY_MS)
    report = forget.run_decay(store, DecayPolicy(superseded_grace_days=90), clock=later, dry_run=False)
    assert report.reasons[old.id] == "superseded_grace"
    assert store.get_fact(old.id).status is FactStatus.ARCHIVED
    assert [f.value for f in V.current(store, "u", "lives_in")] == ["London"]  # successor spared


def test_decay_respects_grace_boundary(store, embedder, clock):
    old = _assert(store, embedder, clock, "Paris")
    _supersede(store, embedder, clock, old.id, "London")
    early = _clk(clock.now_ms() + 89 * _DAY_MS)
    assert old.id not in forget.run_decay(store, DecayPolicy(superseded_grace_days=90), clock=early).archived_ids


def test_decay_ttl_expiry(store, embedder, clock):
    f = _assert(store, embedder, clock, "Paris")
    later = _clk(clock.now_ms() + 31 * _DAY_MS)
    report = forget.run_decay(store, DecayPolicy(ttl_days=30), clock=later, dry_run=False)
    assert report.reasons[f.id] == "ttl_expired" and store.get_fact(f.id).status is FactStatus.ARCHIVED


def test_decay_low_confidence_unaccessed(store, embedder, clock):
    weak = _assert(store, embedder, clock, "maybe", confidence=0.1)
    strong = _assert(store, embedder, clock, "Acme", attribute="works_at", confidence=0.9)
    later = _clk(clock.now_ms() + 200 * _DAY_MS)
    report = forget.run_decay(store, DecayPolicy(unaccessed_age_days=180), clock=later, dry_run=False)
    assert report.reasons[weak.id] == "low_confidence_unaccessed"
    assert strong.id not in report.archived_ids


def test_decay_spares_recently_accessed(store, embedder, clock):
    weak = _assert(store, embedder, clock, "maybe", confidence=0.1)
    later = _clk(clock.now_ms() + 200 * _DAY_MS)
    store.bump_access(weak.id, later.now_ms())  # touched "now"
    assert weak.id not in forget.run_decay(store, DecayPolicy(unaccessed_age_days=180), clock=later).archived_ids


def test_store_bounded_under_churn(store, embedder, clock):
    prev = _assert(store, embedder, clock, "A")
    for city in ["B", "C", "D", "E", "F"]:
        prev = _supersede(store, embedder, clock, prev.id, city)
    forget.run_decay(store, DecayPolicy(superseded_grace_days=0), clock=_clk(clock.now_ms() + _DAY_MS), dry_run=False)
    active = [f for f in store.all_facts() if f.status is FactStatus.ACTIVE]
    superseded = [f for f in store.all_facts() if f.status is FactStatus.SUPERSEDED]
    assert len(active) == 1 and superseded == []  # working set bounded to one belief per slot


def test_decay_never_touches_episodes(store, embedder, clock):
    episode = store.add_episode(
        Episode(kind="message", content="hello", occurred_at=clock.now_ms(), recorded_at=clock.now_ms())
    )
    old = _assert(store, embedder, clock, "Paris")
    _supersede(store, embedder, clock, old.id, "London")
    later = _clk(clock.now_ms() + 365 * _DAY_MS)
    forget.run_decay(store, DecayPolicy(superseded_grace_days=1, ttl_days=1), clock=later, dry_run=False)
    kept = store.get_episode(episode)
    assert kept is not None and kept.content == "hello"  # episodic memory is sacred


# -- purge / redact (irreversible) -----------------------------------------------------------------


def test_purge_removes_fact_and_embedding_but_keeps_audit(store, embedder, clock):
    f = _assert(store, embedder, clock, "Paris")
    forget.purge(store, f.id, clock=clock, reason="gdpr")
    assert store.get_fact(f.id) is None and store.all_facts() == []
    assert any(e.action is AuditAction.PURGE for e in store.audit_for_fact(f.id))  # reasoning outlives the fact


def test_redact_removes_all_entity_facts(store, embedder, clock):
    _assert(store, embedder, clock, "Paris", entity="u", attribute="lives_in")
    _assert(store, embedder, clock, "Acme", entity="u", attribute="works_at")
    _assert(store, embedder, clock, "Berlin", entity="v", attribute="lives_in")
    removed = forget.redact(store, entity_id="u", clock=clock)
    assert removed == 2 and store.facts_for_entity("u") == []
    assert [f.value for f in store.facts_for_entity("v")] == ["Berlin"]  # other entities untouched
