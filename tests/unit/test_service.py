"""MemoryService — the six operations behind the MCP server, tested weight-free with fakes.

Includes the Phase-4 vertical slice (write → conflict-on-key → recall → history) and the ISO-8601
boundary discipline, all deterministic and with no ``mcp`` dependency."""

from __future__ import annotations

import pytest

from palimpsest.embed import HashingBowBackend
from palimpsest.forget import DecayPolicy
from palimpsest.ports import ClassifierResult, FactDraft, NliLabel
from palimpsest.service import MemoryService
from palimpsest.store import Store

_DAY_MS = 86_400_000


def _line_extractor(text: str) -> list[FactDraft]:
    entity, attribute, value = text.split(" ", 2)
    return [FactDraft(entity_id=entity, attribute=attribute, value=value, surface_form=text)]


def _service(*, allow_hard_purge: bool = False, extractor=None):
    from fakes import FixedClock, StubClassifier

    embedder = HashingBowBackend(dim=256)
    store = Store(":memory:", dim=embedder.dim, vec_enabled=False)
    clock = FixedClock(1_700_000_000_000)
    classifier = StubClassifier()
    service = MemoryService(
        store, embedder=embedder, classifier=classifier, extractor=extractor, clock=clock,
        decay_policy=DecayPolicy(allow_hard_purge=allow_hard_purge),
    )
    return service, store, clock, classifier


def _contradiction(classifier, premise, hypothesis):
    classifier.set(premise, hypothesis, ClassifierResult(NliLabel.CONTRADICTION, score=0.95, margin=0.80))


# -- update / recall / timeline --------------------------------------------------------------------


def test_update_reconciles_novel_fact():
    service, _store, _clock, _clf = _service()
    out = service.update(entity_id="u", attribute="lives_in", value="Paris")
    assert out["action"] == "assert" and out["conflict_opened"] is False


def test_vertical_slice_write_conflict_recall_history():
    """The Phase-4 done-criterion: write → conflict-on-key → recall → MCP-shaped history."""
    service, _store, clock, classifier = _service()
    service.update(entity_id="u", attribute="lives_in", value="Paris")
    _contradiction(classifier, "u lives_in Paris", "u lives_in London")
    clock.advance(1000)
    out = service.update(entity_id="u", attribute="lives_in", value="London")
    assert out["action"] == "supersede"

    recalled = service.recall("u lives_in")
    assert recalled["status"] == "ok" and recalled["answer"] == "London"

    history = service.timeline("u", "lives_in")
    assert [v["value"] for v in history["versions"]] == ["Paris", "London"]
    assert history["versions"][0]["status"] == "superseded"
    assert history["versions"][1]["status"] == "active"


def test_recall_abstains_on_unknown_query():
    service, _store, _clock, _clf = _service()
    service.update(entity_id="u", attribute="lives_in", value="London")
    recalled = service.recall("u dislikes anchovies")
    assert recalled["status"] == "unknown" and recalled["answer"] is None and recalled["facts"] == []


# -- conflicts review ------------------------------------------------------------------------------


def test_update_quarantine_opens_conflict_and_surfaces_it():
    service, _store, clock, classifier = _service()
    service.update(entity_id="u", attribute="email", value="real@x.com", trust_level=3)
    _contradiction(classifier, "u email real@x.com", "u email evil@x.com")
    clock.advance(1000)
    out = service.update(entity_id="u", attribute="email", value="evil@x.com", trust_level=0)
    assert out["action"] == "quarantine" and out["conflict_opened"] is True

    surface = service.conflicts()
    assert len(surface["conflicts"]) == 1 and surface["conflicts"][0]["label"] == "contradiction"


# -- remember --------------------------------------------------------------------------------------


def test_remember_stores_episode_and_reconciles():
    service, store, _clock, _clf = _service(extractor=_line_extractor)
    out = service.remember("u lives_in Paris")
    assert out["episode_id"] is not None and out["facts"][0]["action"] == "assert"
    episode = store.get_episode(out["episode_id"])
    assert episode is not None and episode.content == "u lives_in Paris"  # episodic memory kept verbatim
    assert service.recall("u lives_in")["answer"] == "Paris"


def test_remember_without_extractor_raises_before_writing():
    service, store, _clock, _clf = _service()  # no extractor configured
    with pytest.raises(RuntimeError):
        service.remember("u lives_in Paris")
    assert store.unprocessed_episodes() == []  # nothing written on the misconfiguration


# -- forget ----------------------------------------------------------------------------------------


def test_forget_decay_dry_run_then_apply():
    service, store, clock, classifier = _service()
    service.update(entity_id="u", attribute="lives_in", value="Paris")
    _contradiction(classifier, "u lives_in Paris", "u lives_in London")
    clock.advance(1000)
    service.update(entity_id="u", attribute="lives_in", value="London")  # Paris now superseded
    clock.advance(100 * _DAY_MS)

    dry = service.forget(mode="decay", dry_run=True)
    assert dry["dry_run"] is True and len(dry["archived_ids"]) == 1  # the long-superseded Paris

    applied = service.forget(mode="decay", dry_run=False)
    assert applied["dry_run"] is False
    statuses = {f.value: f.status.value for f in store.all_facts()}
    assert statuses["Paris"] == "archived" and statuses["London"] == "active"


def test_forget_purge_requires_opt_in():
    service, store, _clock, _clf = _service(allow_hard_purge=False)
    service.update(entity_id="u", attribute="lives_in", value="Paris")
    fact_id = store.all_facts()[0].id
    with pytest.raises(PermissionError):
        service.forget(mode="purge", fact_id=fact_id)

    opted_in, store2, _c2, _clf2 = _service(allow_hard_purge=True)
    opted_in.update(entity_id="u", attribute="lives_in", value="Paris")
    opted_in.forget(mode="purge", fact_id=store2.all_facts()[0].id)
    assert store2.all_facts() == []


# -- ISO-8601 boundary -----------------------------------------------------------------------------


def test_iso_boundary_parses_in_and_renders_out():
    service, _store, _clock, _clf = _service()
    service.update(entity_id="u", attribute="born_in", value="Paris", occurred_at="2020-01-01T00:00:00Z")
    version = service.timeline("u", "born_in")["versions"][0]
    assert version["valid_from"].startswith("2020-01-01")
    assert version["valid_to"] == "9999-12-31T23:59:59Z"  # open bound renders as the display sentinel


def test_forget_archive_restore_and_redact_dispatch():
    service, store, _clock, _clf = _service(allow_hard_purge=True)
    service.update(entity_id="u", attribute="lives_in", value="Paris")
    fact_id = store.all_facts()[0].id
    assert service.forget(mode="archive", fact_id=fact_id)["mode"] == "archive"
    assert store.get_fact(fact_id).status.value == "archived"
    assert service.forget(mode="restore", fact_id=fact_id)["mode"] == "restore"
    assert store.get_fact(fact_id).status.value == "active"
    assert service.forget(mode="redact", entity_id="u")["removed"] == 1
    assert store.facts_for_entity("u") == []


def test_forget_unknown_mode_raises():
    service, _store, _clock, _clf = _service()
    with pytest.raises(ValueError, match="unknown forget mode"):
        service.forget(mode="bogus")
