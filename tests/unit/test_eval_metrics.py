"""Pure metric tests: token-F1, BLEU, and the run aggregator."""

from __future__ import annotations

import json

import pytest
from eval.metrics import (
    JsonlMetricsWriter,
    QueryRecord,
    aggregate,
    bleu,
    token_f1,
)


def test_token_f1_identical_is_one():
    assert token_f1("the cat sat", "the cat sat") == pytest.approx(1.0)


def test_token_f1_disjoint_is_zero():
    assert token_f1("alpha beta", "gamma delta") == 0.0


def test_token_f1_is_case_and_punctuation_insensitive():
    assert token_f1("Paris.", "paris") == pytest.approx(1.0)


def test_token_f1_partial_overlap():
    # pred {a,b,c}, gold {b,c,d}: same=2 → P=2/3, R=2/3 → F1=2/3
    assert token_f1("a b c", "b c d") == pytest.approx(2 / 3)


def test_token_f1_both_empty_is_one():
    assert token_f1("", "") == 1.0


def test_token_f1_one_empty_is_zero():
    assert token_f1("", "something") == 0.0


def test_bleu_identical_is_high():
    assert bleu("the quick brown fox", "the quick brown fox") > 0.9


def test_bleu_disjoint_is_lower_than_identical():
    # +1 smoothing keeps short disjoint strings off zero, so assert the relative ordering.
    identical = bleu("the quick brown fox jumps", "the quick brown fox jumps")
    disjoint = bleu("alpha beta gamma delta epsilon", "one two three four five")
    assert disjoint < identical and disjoint < 0.4


def test_aggregate_empty():
    summary = aggregate([])
    assert summary["n"] == 0 and summary["accuracy"] == 0.0


def test_aggregate_computes_accuracy_and_latency():
    recs = [
        QueryRecord(query_id="1", provider="p", question="q", correct=True, f1=1.0, total_tokens=10, e2e_ms=5.0),
        QueryRecord(query_id="2", provider="p", question="q", correct=False, f1=0.0, abstained=True, total_tokens=20, e2e_ms=15.0),
    ]
    s = aggregate(recs)
    assert s["n"] == 2
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["mean_f1"] == pytest.approx(0.5)
    assert s["abstention_rate"] == pytest.approx(0.5)
    assert s["mean_total_tokens"] == pytest.approx(15.0)
    assert s["p50_e2e_ms"] in (5.0, 15.0) and s["p95_e2e_ms"] == 15.0


def test_jsonl_writer_roundtrip(tmp_path):
    path = tmp_path / "m.jsonl"
    with JsonlMetricsWriter(path) as w:
        w.write(QueryRecord(query_id="1", provider="naive-rag", question="q?", predicted="a",
                            gold="a", correct=True, f1=1.0, retrieved_ids=[3, 7], total_tokens=12,
                            e2e_ms=4.2))
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    assert obj["provider"] == "naive-rag" and obj["retrieved_ids"] == [3, 7] and obj["correct"] is True
    # every documented field is present
    assert set(obj) >= {
        "query_id", "provider", "question", "predicted", "gold", "correct", "abstained", "f1",
        "retrieved_ids", "prompt_tokens", "completion_tokens", "total_tokens",
        "retrieval_ms", "generation_ms", "e2e_ms",
    }
