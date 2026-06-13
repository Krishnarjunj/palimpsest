"""Bitemporal versioning — exhaustive, exact-assertion unit tests over an injected FixedClock."""

from __future__ import annotations

import pytest

from palimpsest import versioning as V
from palimpsest.ports import INF, AuditAction, Fact, FactStatus
from palimpsest.versioning import AlreadySuperseded


def _clk(t):
    from fakes import FixedClock

    return FixedClock(t)


# -- assert ----------------------------------------------------------------------------------------


def test_assert_defaults_valid_from_to_now(store4):
    f = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", clock=_clk(1000))
    assert f.valid_from == 1000 and f.recorded_at == 1000
    assert f.valid_to == INF and f.superseded_at == INF and f.status is FactStatus.ACTIVE
    assert f.id is not None


def test_assert_explicit_valid_from(store4):
    f = V.assert_fact(store4, entity_id="u", attribute="a", value="v", valid_from=500, clock=_clk(1000))
    assert f.valid_from == 500 and f.recorded_at == 1000


def test_assert_writes_audit(store4):
    f = V.assert_fact(store4, entity_id="u", attribute="a", value="v", clock=_clk(1000))
    entries = store4.audit_for_fact(f.id)
    assert [e.action for e in entries] == [AuditAction.ASSERT]


# -- supersede -------------------------------------------------------------------------------------


def test_supersede_closes_system_axis_only(store4):
    old = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", clock=_clk(1000))
    V.supersede(store4, old.id, Fact(entity_id="u", attribute="city", valid_from=0, recorded_at=0,
                                     value="London"), clock=_clk(2000), reason="correction")
    reloaded = store4.get_fact(old.id)
    assert reloaded.status is FactStatus.SUPERSEDED
    assert reloaded.superseded_at == 2000          # system axis closed
    assert reloaded.valid_to == INF                # valid axis untouched (append-only)


def test_supersede_inserts_active_successor(store4):
    old = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", clock=_clk(1000))
    new = V.supersede(store4, old.id, Fact(entity_id="u", attribute="city", valid_from=2000, recorded_at=0,
                                           value="London"), clock=_clk(2000), reason="x")
    assert new.id != old.id and new.recorded_at == 2000 and new.valid_from == 2000
    assert new.status is FactStatus.ACTIVE and new.superseded_at == INF
    assert [f.value for f in store4.current_facts_for_slot("u", "city")] == ["London"]


def test_supersede_audit_links_incumbent_and_successor(store4):
    old = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", clock=_clk(1000))
    new = V.supersede(store4, old.id, Fact(entity_id="u", attribute="city", valid_from=0, recorded_at=0,
                                           value="London"), clock=_clk(2000), reason="moved")
    audit = [e for e in store4.audit_for_fact(new.id) if e.action is AuditAction.SUPERSEDE]
    assert len(audit) == 1
    assert audit[0].fact_id == new.id and audit[0].related_fact_id == old.id and audit[0].reason == "moved"


def test_double_supersede_raises(store4):
    old = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", clock=_clk(1000))
    V.supersede(store4, old.id, Fact(entity_id="u", attribute="city", valid_from=0, recorded_at=0,
                                     value="London"), clock=_clk(2000), reason="x")
    with pytest.raises(AlreadySuperseded):
        V.supersede(store4, old.id, Fact(entity_id="u", attribute="city", valid_from=0, recorded_at=0,
                                         value="Berlin"), clock=_clk(3000), reason="x")


def test_supersede_unknown_incumbent_raises(store4):
    with pytest.raises(ValueError):
        V.supersede(store4, 999, Fact(entity_id="u", attribute="a", valid_from=0, recorded_at=0,
                                      value="v"), clock=_clk(1), reason="x")


# -- retract ---------------------------------------------------------------------------------------


def test_retract_cuts_valid_to_via_new_version(store4):
    f = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", valid_from=1000,
                      clock=_clk(1000))
    new = V.retract(store4, f.id, valid_to=2000, clock=_clk(1500), reason="moved out")
    assert store4.get_fact(f.id).superseded_at == 1500       # old system version closed
    assert new.valid_from == 1000 and new.valid_to == 2000   # shortened validity on the new version
    assert new.status is FactStatus.ACTIVE


def test_retract_rejects_valid_to_before_valid_from(store4):
    f = V.assert_fact(store4, entity_id="u", attribute="a", value="v", valid_from=1000, clock=_clk(1000))
    with pytest.raises(ValueError):
        V.retract(store4, f.id, valid_to=500, clock=_clk(1500), reason="x")


# -- time-travel reads -----------------------------------------------------------------------------


def test_current_reflects_latest_system_version(store4):
    old = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", clock=_clk(1000))
    V.supersede(store4, old.id, Fact(entity_id="u", attribute="city", valid_from=0, recorded_at=0,
                                     value="London"), clock=_clk(2000), reason="x")
    assert [f.value for f in V.current(store4, "u", "city")] == ["London"]


def test_current_as_of_past_system_time(store4):
    old = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", clock=_clk(1000))
    V.supersede(store4, old.id, Fact(entity_id="u", attribute="city", valid_from=0, recorded_at=0,
                                     value="London"), clock=_clk(2000), reason="x")
    # As the system knew it at t=1500, the live belief was still Paris.
    assert [f.value for f in V.current(store4, "u", "city", as_of_system=1500)] == ["Paris"]


def test_as_of_time_travel(store4):
    old = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", valid_from=1000,
                        clock=_clk(1000))
    V.supersede(store4, old.id, Fact(entity_id="u", attribute="city", valid_from=2000, recorded_at=0,
                                     value="London"), clock=_clk(2000), reason="x")
    # World-time 1500 as known at system-time 1500 → Paris.
    assert [f.value for f in V.as_of(store4, "u", "city", valid_t=1500, system_t=1500)] == ["Paris"]
    # World-time 2500 under current knowledge → London.
    assert [f.value for f in V.as_of(store4, "u", "city", valid_t=2500)] == ["London"]


def test_timeline_orders_by_valid_then_recorded(store4):
    old = V.assert_fact(store4, entity_id="u", attribute="city", value="Paris", valid_from=1000,
                        clock=_clk(1000))
    V.supersede(store4, old.id, Fact(entity_id="u", attribute="city", valid_from=2000, recorded_at=0,
                                     value="London"), clock=_clk(2000), reason="x")
    assert [f.value for f in V.timeline(store4, "u", "city")] == ["Paris", "London"]
