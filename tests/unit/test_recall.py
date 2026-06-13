"""Read-path tests: the pure composite score, ranking, recency, as_of anchoring, and abstention."""

from __future__ import annotations

import pytest

from palimpsest.ports import Fact
from palimpsest.recall import (
    DEFAULT_HALF_LIFE_DAYS,
    RecallConfig,
    composite_score,
    recall,
)

_MS_PER_DAY = 86_400_000
_HALF_LIFE_MS = DEFAULT_HALF_LIFE_DAYS * _MS_PER_DAY


def _stored(store, embedder, entity, text, value, *, vf, conf=1.0):
    store.add_fact(
        Fact(entity_id=entity, attribute="topic", valid_from=vf, recorded_at=vf, value=value,
             confidence=conf),
        embedding=embedder.embed_documents([text])[0],
    )


# -- composite_score (pure) ------------------------------------------------------------------------


def test_composite_score_perfect_match_no_age():
    assert composite_score(1.0, 1.0, 0) == pytest.approx(1.0)


def test_composite_score_half_life_halves():
    assert composite_score(1.0, 1.0, int(_HALF_LIFE_MS)) == pytest.approx(0.5, abs=1e-6)


def test_composite_score_clamps_negative_similarity_to_zero():
    assert composite_score(-0.4, 1.0, 0) == 0.0


def test_composite_score_missing_confidence_is_full():
    assert composite_score(0.8, None, 0) == pytest.approx(0.8)


def test_composite_score_confidence_scales():
    assert composite_score(1.0, 0.5, 0) == pytest.approx(0.5)


def test_composite_score_floors_negative_age():
    assert composite_score(1.0, 1.0, -10_000) == pytest.approx(1.0)


# -- recall ----------------------------------------------------------------------------------------


def test_recall_returns_known_hit(store, embedder, clock):
    _stored(store, embedder, "u", "alice lives in paris", "Paris", vf=clock.now_ms())
    res = recall(store, embedder, "alice lives in paris", k=3, clock=clock)
    assert res.status == "ok" and res.is_known
    assert res.top.value == "Paris"


def test_recall_prefers_more_recent_when_similarity_tied(store, embedder, clock):
    now = clock.now_ms()
    _stored(store, embedder, "u1", "topic", "old", vf=now - 200 * _MS_PER_DAY)
    _stored(store, embedder, "u2", "topic", "new", vf=now - 1 * _MS_PER_DAY)
    res = recall(store, embedder, "topic", k=2, clock=clock)
    assert [s.fact.value for s in res.scored] == ["new", "old"]


def test_recall_as_of_excludes_not_yet_valid_and_anchors_recency(store, embedder, clock):
    # "old" valid from t=1000, "new" valid from t=5000. An as_of=3000 query must see only "old".
    _stored(store, embedder, "u1", "topic", "old", vf=1000)
    _stored(store, embedder, "u2", "topic", "new", vf=5000)
    res = recall(store, embedder, "topic", k=2, as_of=3000, clock=clock)
    assert [s.fact.value for s in res.scored] == ["old"]


def test_recall_abstains_when_evidence_too_old(store, embedder, clock):
    # Same text (similarity 1.0) but the fact is ancient → recency decay drives composite below 0.45.
    _stored(store, embedder, "u", "topic", "stale", vf=0)
    res = recall(store, embedder, "topic", k=1, clock=clock)  # clock now is ~2023, fact at epoch 0
    assert res.status == "unknown"


def test_recall_abstains_on_zero_confidence(store, embedder, clock):
    _stored(store, embedder, "u", "topic", "v", vf=clock.now_ms(), conf=0.0)
    assert recall(store, embedder, "topic", k=1, clock=clock).status == "unknown"


def test_recall_empty_store_is_unknown(store, embedder, clock):
    res = recall(store, embedder, "anything", k=5, clock=clock)
    assert res.status == "unknown" and res.scored == [] and res.top is None


def test_recall_bumps_access_on_returned_facts(store, embedder, clock):
    _stored(store, embedder, "u", "alice paris", "Paris", vf=clock.now_ms())
    fid = store.all_facts()[0].id
    assert store.access_for(fid)[0] == 0
    recall(store, embedder, "alice paris", k=1, clock=clock)
    assert store.access_for(fid)[0] == 1


def test_recall_respects_k(store, embedder, clock):
    for i in range(6):
        _stored(store, embedder, f"u{i}", "topic", f"v{i}", vf=clock.now_ms())
    res = recall(store, embedder, "topic", k=3, clock=clock, config=RecallConfig(k=3))
    assert len(res.scored) == 3
