"""Batched ingest — the cost lever that makes a long-haystack benchmark tractable (option a).

Two things are proven here: (1) ``run_benchmark`` groups a session's turns into capped batches and never
lets a batch cross a session boundary (so reconciliation stays session-ordered in time), with the default
``ingest_batch_size=1`` reproducing the per-turn path exactly; and (2) ``PalimpsestProvider.ingest_batch``
extracts a whole group in a *single* extractor call yet still reconciles a later knowledge-update over its
stale predecessor. All weight-free: the extractor and NLI are injected.
"""

from __future__ import annotations

from eval.baselines import PalimpsestProvider
from eval.longmemeval import LongMemSample, LongMemTurn
from eval.run import run_benchmark

from palimpsest.embed import HashingBowBackend
from palimpsest.ports import ClassifierResult, FactDraft, NliLabel


class _RecordingProvider:
    """Captures each ``ingest_batch`` group so the harness's grouping can be asserted directly."""

    name = "recording"

    def __init__(self) -> None:
        self.batches: list[list[tuple[str, int | None, str | None]]] = []

    def reset(self) -> None:
        self.batches = []

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None:
        self.batches.append([(text, occurred_at, source)])

    def ingest_batch(self, turns: list[tuple[str, int | None, str | None]]) -> None:
        self.batches.append(list(turns))

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        return "", []


def _sample(turns: list[LongMemTurn]) -> LongMemSample:
    return LongMemSample(
        sample_id="s", turns=turns,
        qa=[{"question": "q", "answer": "x", "category": "knowledge-update"}],
    )


def test_run_benchmark_groups_within_session_and_respects_cap():
    turns = [
        LongMemTurn("user", "a", 1, session=0),
        LongMemTurn("user", "b", 2, session=0),
        LongMemTurn("user", "c", 3, session=0),
        LongMemTurn("user", "d", 100, session=1),  # new session ⇒ new batch even though cap not hit
    ]
    provider = _RecordingProvider()
    run_benchmark([_sample(turns)], provider, ingest_batch_size=2)

    # session 0 (3 turns, cap 2) → [a, b], [c]; session 1 → [d]. Order preserved, no cross-session batch.
    assert [len(b) for b in provider.batches] == [2, 1, 1]
    assert [text for batch in provider.batches for text, _oa, _src in batch] == ["a", "b", "c", "d"]


def test_batch_size_one_reproduces_per_turn_ingest():
    turns = [LongMemTurn("user", t, i, session=0) for i, t in enumerate(["a", "b", "c"])]
    provider = _RecordingProvider()
    run_benchmark([_sample(turns)], provider, ingest_batch_size=1)
    assert [len(b) for b in provider.batches] == [1, 1, 1]  # one turn per batch — the original path


def _block_extractor(calls: list[str]):
    """A deterministic block-aware extractor: one 'entity attr value' fact per line (speaker prefix
    stripped). Records every call so we can assert a whole group costs exactly one extraction."""

    def extract(text: str) -> list[FactDraft]:
        calls.append(text)
        drafts: list[FactDraft] = []
        for line in text.splitlines():
            body = line.split(": ", 1)[-1]  # drop the "speaker: " tag the provider adds
            parts = body.split(" ", 2)
            if len(parts) == 3:
                entity, attribute, value = parts
                drafts.append(
                    FactDraft(entity_id=entity, attribute=attribute, value=value, surface_form=body)
                )
        return drafts

    return extract


def test_palimpsest_ingest_batch_extracts_once_per_group_and_reconciles():
    from fakes import StubClassifier

    calls: list[str] = []
    classifier = StubClassifier()
    classifier.set(
        "u lives_in Paris", "u lives_in London",
        ClassifierResult(NliLabel.CONTRADICTION, score=0.95, margin=0.80),
    )
    provider = PalimpsestProvider(
        embedder=HashingBowBackend(dim=256), classifier=classifier,
        extractor=_block_extractor(calls),
    )

    # One group, two turns → ONE extraction call that yields two facts (the cost lever).
    provider.ingest_batch([("u lives_in Paris", 1000, "user"), ("u job_title Engineer", 1000, "user")])
    assert len(calls) == 1

    # A later session supersedes the stale value — reconciliation survives batching.
    provider.ingest_batch([("u lives_in London", 2000, "user")])
    assert len(calls) == 2

    block, _ids = provider.context("u lives_in")
    assert "London" in block and "Paris" not in block  # latest wins; predecessor retired, not retrieved
    assert block.count("London") == 1  # one current value for the slot — no stale duplicate left behind
    assert "Engineer" in provider.context("u job_title")[0]  # the co-extracted fact is retrievable too
