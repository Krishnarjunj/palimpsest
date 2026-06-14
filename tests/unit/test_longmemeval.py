"""LongMemEval loader — parse a synthetic, LongMemEval-shaped fixture and assert the flattening,
dating, category preservation, and the differentiator filter, all deterministically (no dataset)."""

from __future__ import annotations

import pathlib

from eval.longmemeval import (
    CATEGORY_KNOWLEDGE_UPDATE,
    filter_by_category,
    iter_questions,
    load_longmemeval,
)

_FIXTURE = pathlib.Path(__file__).parent.parent / "fixtures" / "longmemeval_synthetic.json"


def test_loads_one_sample_per_question():
    samples = load_longmemeval(_FIXTURE)
    assert [s.sample_id for s in samples] == ["ku_001", "temp_001"]
    # Each LongMemEval item carries exactly one QA.
    assert all(len(s.qa) == 1 for s in samples)


def test_flattens_and_dates_turns_in_order():
    sample = load_longmemeval(_FIXTURE)[0]
    assert [t.text for t in sample.turns][0] == "I just started at Acme as an analyst."
    assert len(sample.turns) == 4  # two sessions, two turns each
    # Dates parsed (not the monotonic fallback): the second session sorts strictly after the first.
    occurred = [t.occurred_at for t in sample.turns]
    assert occurred == sorted(occurred)
    assert occurred[2] > occurred[1]  # session boundary advances by the real date gap


def test_category_is_preserved():
    samples = load_longmemeval(_FIXTURE)
    assert samples[0].qa[0]["category"] == CATEGORY_KNOWLEDGE_UPDATE
    assert samples[0].qa[0]["answer"] == "Globex"


def test_iter_questions_yields_stable_tuples():
    rows = list(iter_questions(load_longmemeval(_FIXTURE)))
    assert rows[0] == ("ku_001::0", "Where does the user currently work?", "Globex", "knowledge-update")
    assert rows[1][3] == "temporal-reasoning"


def test_filter_by_category_keeps_differentiators():
    samples = load_longmemeval(_FIXTURE)
    assert len(filter_by_category(samples)) == 2  # both knowledge-update and temporal-reasoning
    only_ku = filter_by_category(samples, [CATEGORY_KNOWLEDGE_UPDATE])
    assert [s.sample_id for s in only_ku] == ["ku_001"]
