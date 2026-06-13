"""End-to-end: load a LoCoMo-shaped fixture, run baselines through the harness, and produce a real
(weight-free, judge-free) number with per-query JSONL — the Phase-1 deliverable, exercised offline.
"""

from __future__ import annotations

import json
import pathlib

from eval.baselines import NaiveRagProvider, NoMemoryProvider
from eval.locomo import iter_questions, load_locomo
from eval.metrics import JsonlMetricsWriter
from eval.run import run_benchmark

from palimpsest.embed import HashingBowBackend

FIXTURE = pathlib.Path(__file__).parent.parent / "fixtures" / "locomo_synthetic.json"


def test_loader_flattens_sessions_and_questions():
    samples = load_locomo(FIXTURE)
    assert [s.sample_id for s in samples] == ["syn-1", "syn-2"]
    # syn-1 has 3 + 2 turns across two sessions, dated and ordered.
    assert len(samples[0].turns) == 5
    assert samples[0].turns[0].text.startswith("I just moved to Paris")
    # session_2 turns are dated later than session_1 turns.
    assert samples[0].turns[-1].occurred_at > samples[0].turns[0].occurred_at
    qs = list(iter_questions(samples))
    assert len(qs) == 5  # 3 + 2 questions
    assert qs[0][0] == "syn-1::0"


def test_naive_rag_runs_end_to_end_and_emits_jsonl(tmp_path):
    samples = load_locomo(FIXTURE)
    provider = NaiveRagProvider(HashingBowBackend(dim=512))
    jsonl = tmp_path / "naive.jsonl"
    with JsonlMetricsWriter(jsonl) as writer:
        records, summary = run_benchmark(samples, provider, k=3, writer=writer)

    # one record per question, all from naive-rag, with consistent token accounting.
    assert summary["n"] == 5
    assert len(records) == 5
    assert all(r.provider == "naive-rag" for r in records)
    assert all(r.total_tokens == r.prompt_tokens + r.completion_tokens for r in records)
    assert all(r.e2e_ms >= 0 for r in records)

    # a real number came out, and retrieval actually worked on at least one question.
    assert 0.0 < summary["mean_f1"] <= 1.0
    assert any(r.f1 > 0 for r in records)

    # the city question must surface "Paris" from the retrieved context.
    city = next(r for r in records if r.query_id == "syn-1::0")
    assert "paris" in city.predicted.lower()

    # JSONL is one valid object per line, matching the record count.
    lines = jsonl.read_text().strip().splitlines()
    assert len(lines) == 5
    assert all(json.loads(line)["provider"] == "naive-rag" for line in lines)


def test_naive_rag_beats_no_memory_floor(tmp_path):
    samples = load_locomo(FIXTURE)
    _, naive = run_benchmark(samples, NaiveRagProvider(HashingBowBackend(dim=512)), k=3)
    _, floor = run_benchmark(samples, NoMemoryProvider(), k=3)
    # The whole point of memory: retrieval lifts the score over the no-memory floor.
    assert naive["mean_f1"] > floor["mean_f1"]
    assert floor["abstention_rate"] == 1.0  # no context ⇒ the extractive answerer always abstains
