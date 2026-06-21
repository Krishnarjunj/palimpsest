"""NLI edge — exact-assertion tests for the pure decode (``result_from_probs``) and the pure gold-set
statistics (accuracy / contradiction-recall / Wilson interval). The model itself never loads here; its
real-world accuracy is the subject of the separate ``weights``-marked statistical test."""

from __future__ import annotations

import pytest
from eval.nli_eval import (
    accuracy,
    contradiction_recall,
    evaluate,
    load_gold,
    wilson_interval,
)

from palimpsest.nli import DebertaNliClassifier, canonical_label, result_from_probs
from palimpsest.ports import ClassifierResult, NliLabel

# -- result_from_probs -----------------------------------------------------------------------------


def test_result_from_probs_picks_argmax_and_margin():
    r = result_from_probs({
        NliLabel.CONTRADICTION: 0.7, NliLabel.NEUTRAL: 0.2, NliLabel.ENTAILMENT: 0.1
    })
    assert r.label is NliLabel.CONTRADICTION
    assert r.score == pytest.approx(0.7) and r.margin == pytest.approx(0.5)


def test_result_from_probs_single_class_margin_is_score():
    r = result_from_probs({NliLabel.ENTAILMENT: 0.9})
    assert r.label is NliLabel.ENTAILMENT and r.margin == pytest.approx(0.9)


def test_result_from_probs_empty_raises():
    with pytest.raises(ValueError):
        result_from_probs({})


# -- canonical_label -------------------------------------------------------------------------------


def test_canonical_label_normalizes_case_and_synonyms():
    assert canonical_label("CONTRADICTION") is NliLabel.CONTRADICTION
    assert canonical_label("entail") is NliLabel.ENTAILMENT


def test_canonical_label_unknown_raises():
    with pytest.raises(ValueError):
        canonical_label("LABEL_3")


def test_classifier_constructs_without_weights():
    assert DebertaNliClassifier().name == "deberta-v3-nli"


# -- wilson_interval -------------------------------------------------------------------------------


def test_wilson_interval_known_value():
    lo, hi = wilson_interval(8, 10)
    assert lo == pytest.approx(0.4901, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)


def test_wilson_interval_is_ordered_and_clamped():
    lo, hi = wilson_interval(10, 10)
    assert 0.0 <= lo <= hi <= 1.0


def test_wilson_interval_empty_is_vacuous():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_interval_rejects_out_of_range():
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


# -- accuracy / contradiction_recall ---------------------------------------------------------------


def test_accuracy_exact():
    pred = [NliLabel.CONTRADICTION, NliLabel.NEUTRAL, NliLabel.ENTAILMENT, NliLabel.NEUTRAL]
    gold = [NliLabel.CONTRADICTION, NliLabel.NEUTRAL, NliLabel.ENTAILMENT, NliLabel.CONTRADICTION]
    assert accuracy(pred, gold) == pytest.approx(0.75)


def test_accuracy_length_mismatch_raises():
    with pytest.raises(ValueError):
        accuracy([NliLabel.NEUTRAL], [])


def test_contradiction_recall_counts_only_gold_contradictions():
    pred = ["contradiction", "neutral", "contradiction"]
    gold = ["contradiction", "contradiction", "neutral"]
    assert contradiction_recall(pred, gold) == pytest.approx(0.5)  # 1 of 2 gold contradictions caught


def test_contradiction_recall_no_contradictions_is_zero():
    assert contradiction_recall(["neutral"], ["neutral"]) == 0.0


def test_cohens_kappa_perfect_and_below_chance():
    from eval.nli_eval import cohens_kappa

    labels = [NliLabel.CONTRADICTION, NliLabel.NEUTRAL, NliLabel.ENTAILMENT]
    assert cohens_kappa(labels, labels) == pytest.approx(1.0)  # two judges in perfect agreement
    # Total disagreement on a balanced 2-label set is maximally below chance.
    assert cohens_kappa(["contradiction", "neutral"], ["neutral", "contradiction"]) == pytest.approx(-1.0)


# -- gold set + evaluate ---------------------------------------------------------------------------


def test_gold_set_loads_and_is_balanced():
    gold = load_gold()
    # The gold set is sized for a statistically meaningful gate (Wilson width), not a fixed count;
    # assert a sensible floor and a balance that keeps every class well-represented rather than a
    # brittle exact cardinality.
    assert len(gold) >= 60
    by_label = {label: sum(g.label is label for g in gold) for label in NliLabel}
    assert by_label[NliLabel.UNCERTAIN] == 0  # UNCERTAIN is a policy verdict, never a gold label
    assert by_label[NliLabel.CONTRADICTION] >= 20
    assert by_label[NliLabel.ENTAILMENT] >= 15
    assert by_label[NliLabel.NEUTRAL] >= 15
    # No single class dominates: each is within a 2x ratio of the others.
    counts = [by_label[label] for label in (NliLabel.CONTRADICTION, NliLabel.ENTAILMENT, NliLabel.NEUTRAL)]
    assert max(counts) <= 2 * min(counts)


def _oracle(gold):
    """A perfect classifier over the gold set (drives evaluate deterministically, no weights)."""
    from fakes import StubClassifier

    table = {
        (ex.premise, ex.hypothesis): ClassifierResult(ex.label, score=0.99, margin=0.95)
        for ex in gold
    }
    return StubClassifier(table=table)


def test_evaluate_perfect_classifier_scores_one():
    gold = load_gold()
    report = evaluate(_oracle(gold), gold)
    assert report["accuracy"] == pytest.approx(1.0)
    assert report["contradiction_recall"] == pytest.approx(1.0)
    assert report["n"] == float(len(gold))
    # A perfect score still carries honest interval width from a finite gold set: the Wilson lower
    # bound sits below 1.0 (never claims certainty) but above 0.8 at this sample size.
    assert 0.8 < report["accuracy_wilson_low"] < 1.0
    assert report["contradiction_recall_wilson_low"] < 1.0


def test_evaluate_penalizes_a_missed_contradiction():
    gold = load_gold()
    table = {
        (ex.premise, ex.hypothesis): ClassifierResult(ex.label, score=0.99, margin=0.95)
        for ex in gold
    }
    # Flip the first gold contradiction to neutral → one miss in both accuracy and recall.
    first_contra = next(ex for ex in gold if ex.label is NliLabel.CONTRADICTION)
    table[(first_contra.premise, first_contra.hypothesis)] = ClassifierResult(
        NliLabel.NEUTRAL, score=0.6, margin=0.3
    )
    from fakes import StubClassifier

    n = len(gold)
    n_contra = sum(ex.label is NliLabel.CONTRADICTION for ex in gold)
    report = evaluate(StubClassifier(table=table), gold)
    # Exactly one miss, which dents both accuracy and contradiction-recall by one over the count.
    assert report["accuracy"] == pytest.approx((n - 1) / n)
    assert report["contradiction_recall"] == pytest.approx((n_contra - 1) / n_contra)
