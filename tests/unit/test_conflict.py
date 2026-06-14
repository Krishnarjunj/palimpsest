"""Conflict layer — exhaustive exact-assertion tests for the pure ``decide`` policy, plus end-to-end
``ingest_fact`` tests over a real store with a scripted (deterministic) classifier.

The probabilistic NLI verdict enters only as an injected :class:`ClassifierResult`, so every assertion
here is exact: the policy table and the apply step are deterministic core, not a model."""

from __future__ import annotations

from palimpsest import conflict as C
from palimpsest import versioning as V
from palimpsest.conflict import PolicyConfig, decide, ingest_fact
from palimpsest.ports import (
    AuditAction,
    CandidateFact,
    ClassifierResult,
    ConflictState,
    Fact,
    FactStatus,
    NliLabel,
)

# -- builders --------------------------------------------------------------------------------------


def _cand(value="London", *, attribute="lives_in", entity="u", trust=0, polarity="affirm",
          value_num=None, confidence=None, occurred_at=None):
    return CandidateFact(
        entity_id=entity, attribute=attribute, embedding=[0.0, 0.0, 0.0, 0.0], value=value,
        value_num=value_num, trust_level=trust, polarity=polarity, confidence=confidence,
        occurred_at=occurred_at,
    )


def _inc(value="Paris", *, attribute="lives_in", entity="u", trust=0, fid=1, value_num=None):
    return Fact(
        entity_id=entity, attribute=attribute, valid_from=1000, recorded_at=1000, value=value,
        value_num=value_num, trust_level=trust, id=fid,
    )


def _res(label, *, margin=0.5, score=0.9):
    return ClassifierResult(label, score=score, margin=margin)


# -- decide: trivial cases -------------------------------------------------------------------------


def test_decide_novel_when_no_incumbents():
    d = decide(_cand(), [])
    assert d.action is AuditAction.ASSERT and d.reason_code == "novel" and d.incumbent_fact_id is None


# -- decide: contradiction × trust -----------------------------------------------------------------


def test_decide_same_slot_contradiction_equal_trust_supersedes_by_recency():
    d = decide(_cand(trust=0), [(_inc(trust=0), _res(NliLabel.CONTRADICTION))])
    assert d.action is AuditAction.SUPERSEDE and d.reason_code == "contradiction_recency"
    assert d.incumbent_fact_id == 1 and d.label == "contradiction"


def test_decide_equal_trust_quarantines_when_policy_requires_corroboration():
    policy = PolicyConfig(equal_trust_supersedes=False)
    d = decide(_cand(trust=0), [(_inc(trust=0), _res(NliLabel.CONTRADICTION))], policy)
    assert d.action is AuditAction.QUARANTINE and d.reason_code == "contradiction_equal_trust"


def test_decide_higher_trust_supersedes():
    d = decide(_cand(trust=5), [(_inc(trust=1), _res(NliLabel.CONTRADICTION))])
    assert d.action is AuditAction.SUPERSEDE and d.reason_code == "contradiction_higher_trust"


def test_decide_lower_trust_is_quarantined_poisoning_resistance():
    d = decide(_cand(trust=0), [(_inc(trust=3), _res(NliLabel.CONTRADICTION))])
    assert d.action is AuditAction.QUARANTINE and d.reason_code == "contradiction_lower_trust"
    assert d.incumbent_fact_id == 1


def test_decide_cross_slot_contradiction_is_quarantined():
    inc = _inc(attribute="works_at", value="Acme")
    d = decide(_cand(attribute="lives_in"), [(inc, _res(NliLabel.CONTRADICTION))])
    assert d.action is AuditAction.QUARANTINE and d.reason_code == "cross_slot_contradiction"


# -- decide: margin downgrade ----------------------------------------------------------------------


def test_decide_low_margin_contradiction_downgrades_to_uncertain_quarantine():
    d = decide(_cand(), [(_inc(), _res(NliLabel.CONTRADICTION, margin=0.05))])
    assert d.action is AuditAction.QUARANTINE and d.reason_code == "uncertain" and d.label == "uncertain"


def test_decide_high_margin_contradiction_is_not_downgraded():
    d = decide(_cand(), [(_inc(), _res(NliLabel.CONTRADICTION, margin=0.5))])
    assert d.action is AuditAction.SUPERSEDE


# -- decide: entailment / neutral / duplicate ------------------------------------------------------


def test_decide_same_slot_entailment_merges():
    d = decide(_cand(value="France"), [(_inc(value="Paris"), _res(NliLabel.ENTAILMENT))])
    assert d.action is AuditAction.MERGE and d.reason_code == "corroboration"


def test_decide_cross_slot_entailment_skips_neighbor():
    inc = _inc(attribute="born_in", value="Paris")
    d = decide(_cand(attribute="lives_in", value="Paris"), [(inc, _res(NliLabel.ENTAILMENT))])
    assert d.action is AuditAction.SKIP and d.reason_code == "entailed_neighbor"


def test_decide_identical_fact_is_a_duplicate_even_under_contradiction_label():
    # The structural same-value guard fires before the (erroneous) NLI verdict can act.
    d = decide(_cand(value="Paris"), [(_inc(value="Paris"), _res(NliLabel.CONTRADICTION))])
    assert d.action is AuditAction.SKIP and d.reason_code == "duplicate"


def test_decide_same_slot_neutral_different_value_coexists():
    d = decide(_cand(attribute="has_pet", value="cat"),
               [(_inc(attribute="has_pet", value="dog"), _res(NliLabel.NEUTRAL))])
    assert d.action is AuditAction.ASSERT and d.reason_code == "coexist" and d.incumbent_fact_id is None


def test_decide_cross_slot_neutral_is_unrelated_assert():
    inc = _inc(attribute="likes", value="coffee")
    d = decide(_cand(attribute="lives_in", value="Paris"), [(inc, _res(NliLabel.NEUTRAL))])
    assert d.action is AuditAction.ASSERT and d.reason_code == "unrelated"


# -- decide: negation ------------------------------------------------------------------------------


def test_decide_negation_retracts_same_slot_incumbent():
    d = decide(_cand(polarity="negate", value=None), [(_inc(value="Paris"), _res(NliLabel.NEUTRAL))])
    assert d.action is AuditAction.RETRACT and d.reason_code == "negation" and d.incumbent_fact_id == 1


def test_decide_negation_with_no_target_skips():
    d = decide(_cand(polarity="negate"), [])
    assert d.action is AuditAction.SKIP and d.reason_code == "negation_no_target"


# -- decide: multi-incumbent priority --------------------------------------------------------------


def test_decide_duplicate_beats_contradiction_under_priority():
    # One incumbent says supersede, another is an exact duplicate → the conservative SKIP wins.
    dup = _inc(value="London", fid=2)
    contra = _inc(value="Paris", fid=1)
    d = decide(_cand(value="London"),
               [(contra, _res(NliLabel.CONTRADICTION)), (dup, _res(NliLabel.NEUTRAL))])
    assert d.action is AuditAction.SKIP and d.reason_code == "duplicate"


def test_decide_supersede_beats_coexist_under_priority():
    contra = _inc(value="Paris", fid=1)
    coexist = _inc(value="Berlin", fid=2)
    d = decide(_cand(value="London"),
               [(coexist, _res(NliLabel.NEUTRAL)), (contra, _res(NliLabel.CONTRADICTION))])
    assert d.action is AuditAction.SUPERSEDE and d.incumbent_fact_id == 1


def test_decide_cross_slot_quarantine_beats_same_slot_supersede():
    same = _inc(value="Paris", fid=1)
    other = _inc(attribute="works_at", value="Acme", fid=2)
    d = decide(_cand(value="London"),
               [(same, _res(NliLabel.CONTRADICTION)), (other, _res(NliLabel.CONTRADICTION))])
    assert d.action is AuditAction.QUARANTINE and d.incumbent_fact_id == 2


# -- ingest_fact: end-to-end over a real store -----------------------------------------------------


def _emb(embedder, candidate):
    """Attach a real embedding (matching the store dim) to a candidate's surface form."""
    surface = C._candidate_surface(candidate)
    candidate.embedding = embedder.embed_documents([surface])[0]
    return candidate


def test_ingest_novel_then_supersede(store, embedder, classifier, clock):
    paris = _emb(embedder, _cand(value="Paris"))
    d0 = ingest_fact(store, paris, classifier=classifier, clock=clock)
    assert d0.action is AuditAction.ASSERT
    assert [f.value for f in V.current(store, "u", "lives_in")] == ["Paris"]

    classifier.set("u lives_in Paris", "u lives_in London", _res(NliLabel.CONTRADICTION))
    london = _emb(embedder, _cand(value="London"))
    d1 = ingest_fact(store, london, classifier=classifier, clock=clock.advance(1000))
    assert d1.action is AuditAction.SUPERSEDE
    assert [f.value for f in V.current(store, "u", "lives_in")] == ["London"]
    assert [f.value for f in V.timeline(store, "u", "lives_in")] == ["Paris", "London"]


def test_ingest_poisoning_quarantines_and_opens_conflict(store, embedder, clock):
    from fakes import StubClassifier

    classifier = StubClassifier()
    trusted = _emb(embedder, _cand(attribute="email", value="real@x.com", trust=3))
    ingest_fact(store, trusted, classifier=classifier, clock=clock)

    classifier.set("u email real@x.com", "u email evil@x.com", _res(NliLabel.CONTRADICTION))
    poison = _emb(embedder, _cand(attribute="email", value="evil@x.com", trust=0))
    d = ingest_fact(store, poison, classifier=classifier, clock=clock.advance(1000))

    assert d.action is AuditAction.QUARANTINE
    assert [f.value for f in V.current(store, "u", "email")] == ["real@x.com"]  # belief held
    conflicts = store.open_conflicts("u", "email")
    assert len(conflicts) == 1 and conflicts[0].label == "contradiction"
    quarantined = [f for f in store.all_facts() if f.status is FactStatus.QUARANTINED]
    assert [f.value for f in quarantined] == ["evil@x.com"]


def test_ingest_duplicate_is_skipped(store, embedder, classifier, clock):
    paris = _emb(embedder, _cand(value="Paris"))
    ingest_fact(store, paris, classifier=classifier, clock=clock)
    again = _emb(embedder, _cand(value="Paris"))
    d = ingest_fact(store, again, classifier=classifier, clock=clock.advance(1000))
    assert d.action is AuditAction.SKIP and d.reason_code == "duplicate"
    assert len(V.timeline(store, "u", "lives_in")) == 1  # no new version


def test_ingest_neutral_same_slot_coexists(store, embedder, clock):
    from fakes import StubClassifier

    classifier = StubClassifier()  # default NEUTRAL, high margin
    ingest_fact(store, _emb(embedder, _cand(attribute="has_pet", value="dog")),
                classifier=classifier, clock=clock)
    ingest_fact(store, _emb(embedder, _cand(attribute="has_pet", value="cat")),
                classifier=classifier, clock=clock.advance(1000))
    assert sorted(f.value for f in V.current(store, "u", "has_pet")) == ["cat", "dog"]


def test_ingest_negation_retracts_validity(store, embedder, classifier, clock):
    paris = _emb(embedder, _cand(value="Paris", occurred_at=1000))
    ingest_fact(store, paris, classifier=classifier, clock=clock)
    negate = _emb(embedder, _cand(value=None, polarity="negate", occurred_at=2000))
    d = ingest_fact(store, negate, classifier=classifier, clock=clock.advance(5000))
    assert d.action is AuditAction.RETRACT
    assert [f.value for f in V.as_of(store, "u", "lives_in", valid_t=1500)] == ["Paris"]
    assert [f.value for f in V.as_of(store, "u", "lives_in", valid_t=2500)] == []  # validity cut at 2000


def test_ingest_batch_returns_one_decision_each(store, embedder, classifier, clock):
    cands = [
        _emb(embedder, _cand(attribute="likes", value="tea")),
        _emb(embedder, _cand(attribute="job_title", value="Engineer")),
    ]
    decisions = C.ingest(store, cands, classifier=classifier, clock=clock)
    assert [d.action for d in decisions] == [AuditAction.ASSERT, AuditAction.ASSERT]


# -- review surface: conflicts() + resolve_conflict ------------------------------------------------


def _quarantine(store, embedder, clock):
    """Drive a poisoning quarantine and return the open conflict it opened."""
    from fakes import StubClassifier

    classifier = StubClassifier()
    ingest_fact(store, _emb(embedder, _cand(attribute="email", value="real@x.com", trust=3)),
                classifier=classifier, clock=clock)
    classifier.set("u email real@x.com", "u email evil@x.com", _res(NliLabel.CONTRADICTION))
    ingest_fact(store, _emb(embedder, _cand(attribute="email", value="evil@x.com", trust=0)),
                classifier=classifier, clock=clock.advance(1000))
    return store.open_conflicts("u", "email")[0]


def test_conflicts_surface_lists_open(store, embedder, clock):
    _quarantine(store, embedder, clock)
    assert len(C.conflicts(store)) == 1
    assert C.conflicts(store, "u", "email")[0].label == "contradiction"


def test_resolve_accept_promotes_quarantined_candidate(store, embedder, clock):
    conflict = _quarantine(store, embedder, clock)
    resolved = C.resolve_conflict(store, conflict.id, accept=True, clock=clock.advance(1000))
    assert resolved is not None and resolved.state is ConflictState.RESOLVED
    assert [f.value for f in V.current(store, "u", "email")] == ["evil@x.com"]  # candidate promoted
    assert C.conflicts(store) == []


def test_resolve_reject_keeps_incumbent_and_archives_candidate(store, embedder, clock):
    conflict = _quarantine(store, embedder, clock)
    C.resolve_conflict(store, conflict.id, accept=False, clock=clock.advance(1000))
    assert [f.value for f in V.current(store, "u", "email")] == ["real@x.com"]  # belief held
    archived = [f.value for f in store.all_facts() if f.status is FactStatus.ARCHIVED]
    assert archived == ["evil@x.com"]
    assert C.conflicts(store) == []


def test_resolve_unknown_or_already_resolved_returns_none(store, embedder, clock):
    assert C.resolve_conflict(store, 999, accept=True, clock=clock) is None
    conflict = _quarantine(store, embedder, clock)
    C.resolve_conflict(store, conflict.id, accept=True, clock=clock.advance(1000))
    assert C.resolve_conflict(store, conflict.id, accept=True, clock=clock.advance(1000)) is None
