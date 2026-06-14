"""Episodic → semantic consolidation — the idempotent, crash-safe loop, tested weight-free with an
injected deterministic extractor (no LLM, no weights)."""

from __future__ import annotations

from palimpsest import versioning as V
from palimpsest.consolidate import ConsolidationCheckpoint, consolidate, diff_checkpoints
from palimpsest.ports import Episode, FactDraft


def _draft_extractor(text: str) -> list[FactDraft]:
    """'entity attribute value' -> one FactDraft (a deterministic stand-in for the LLM extractor)."""
    entity, attribute, value = text.split(" ", 2)
    return [FactDraft(entity_id=entity, attribute=attribute, value=value, surface_form=text)]


def _episode(store, content: str, t: int) -> int:
    return store.add_episode(Episode(kind="message", content=content, occurred_at=t, recorded_at=t))


def test_consolidate_ingests_and_is_idempotent(store, embedder, classifier, clock):
    _episode(store, "u lives_in Paris", 1000)
    _episode(store, "u works_at Acme", 2000)
    report = consolidate(store, extractor=_draft_extractor, embedder=embedder, classifier=classifier, clock=clock)
    assert report.processed == 2 and report.ingested == 2
    assert [f.value for f in V.current(store, "u", "lives_in")] == ["Paris"]
    # Re-running processes nothing — episodes were marked processed only after their facts ingested.
    again = consolidate(store, extractor=_draft_extractor, embedder=embedder, classifier=classifier, clock=clock)
    assert again.processed == 0


def test_consolidate_dry_run_mutates_nothing(store, embedder, classifier, clock):
    eid = _episode(store, "u lives_in Paris", 1000)
    report = consolidate(
        store, extractor=_draft_extractor, embedder=embedder, classifier=classifier, clock=clock, dry_run=True
    )
    assert report.processed == 1 and report.ingested == 0
    assert store.all_facts() == []
    assert [e.id for e in store.unprocessed_episodes()] == [eid]  # not marked processed
    assert report.checkpoint.dispositions[eid] == "would_ingest:1"


def test_consolidate_records_disposition_per_episode(store, embedder, classifier, clock):
    eid = _episode(store, "u lives_in Paris", 1000)
    report = consolidate(store, extractor=_draft_extractor, embedder=embedder, classifier=classifier, clock=clock)
    assert report.checkpoint.dispositions[eid] == "assert"


def test_diff_checkpoints_flags_changed_disposition():
    a = ConsolidationCheckpoint(run_id="a", dispositions={1: "assert", 2: "assert"})
    b = ConsolidationCheckpoint(run_id="b", dispositions={1: "assert", 2: "skip"})
    assert diff_checkpoints(a, b) == {2: ("assert", "skip")}  # the silently-dropped/changed fact is caught
    assert diff_checkpoints(a, a) == {}
