"""Contract import-smoke: every module imports cleanly and exposes its pinned surface.

This both guards the cross-module contract and exercises the import-time definitions of the modules
whose logic lands in later phases (their ``NotImplementedError`` bodies are excluded from coverage).
"""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "palimpsest",
    "palimpsest.ports",
    "palimpsest.store",
    "palimpsest.versioning",
    "palimpsest.recall",
    "palimpsest.conflict",
    "palimpsest.forget",
    "palimpsest.embed",
    "palimpsest.extract",
    "palimpsest.consolidate",
    "palimpsest.server",
    "palimpsest.llm",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    assert importlib.import_module(name) is not None


def test_contract_surface_exists():
    from palimpsest import INF, CandidateFact, Fact, FactStatus, NliLabel

    assert INF == 9_999_999_999_999
    f = Fact(entity_id="u", attribute="a", valid_from=0, recorded_at=0, value="v")
    assert f.is_open_valid and f.is_current
    assert FactStatus.ACTIVE == "active" and NliLabel.CONTRADICTION == "contradiction"
    assert CandidateFact(entity_id="u", attribute="a", embedding=[0.0]).trust_level == 0


def test_config_dataclasses_construct():
    from palimpsest.conflict import ACTION_PRIORITY, Decision, PolicyConfig
    from palimpsest.forget import DecayPolicy, DecayReport
    from palimpsest.ports import AuditAction
    from palimpsest.recall import RecallConfig, RecallResult

    assert PolicyConfig().uncertainty_margin == 0.20
    assert DecayPolicy().allow_hard_purge is False
    assert RecallConfig().k == 5
    assert RecallResult(status="unknown", query="q").top is None
    assert DecayReport(dry_run=True).archived_ids == []
    assert Decision(action=AuditAction.SKIP, reason_code="x", detail="y").incumbent_fact_id is None
    assert AuditAction.QUARANTINE in ACTION_PRIORITY


def test_stub_logic_raises_not_implemented():
    """The not-yet-built entry points should fail loudly, not return a wrong answer."""
    from palimpsest import versioning

    with pytest.raises(NotImplementedError):
        versioning.timeline(None, "u", "a")
