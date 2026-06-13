"""Per-query metrics: correctness scoring (token-F1 / BLEU) + a JSONL record with tokens & latency.

The JSONL schema (one object per query) is the Phase-0 contract for everything downstream
(report tables, ablation deltas, cost-quality scatter):

    query_id            str    benchmark-local id
    provider            str    no-memory | naive-rag | full-context | palimpsest
    question            str
    predicted           str    the answerer's output
    gold                str     reference answer
    correct             bool    judge / exact-match verdict
    abstained           bool    provider returned "unknown" instead of guessing
    f1                  float   token-level F1 vs gold
    retrieved_ids       list[int]
    prompt_tokens       int     via Ollama eval_count fields
    completion_tokens   int
    total_tokens        int
    retrieval_ms        float   perf_counter deltas
    generation_ms       float
    e2e_ms              float
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(slots=True)
class QueryRecord:
    query_id: str
    provider: str
    question: str
    predicted: str = ""
    gold: str = ""
    correct: bool = False
    abstained: bool = False
    f1: float = 0.0
    retrieved_ids: list[int] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    e2e_ms: float = 0.0


def _tokenize(text: str) -> list[str]:
    """Lowercase, strip punctuation to spaces, split — implemented in Phase 1."""
    raise NotImplementedError


def token_f1(predicted: str, gold: str) -> float:
    """Token-overlap F1 between prediction and reference. Pure; unit-tested in Phase 1."""
    raise NotImplementedError


def bleu(predicted: str, gold: str) -> float:
    """A small sentence-BLEU (up to 4-grams, smoothed). Pure; unit-tested in Phase 1."""
    raise NotImplementedError


class JsonlMetricsWriter:
    """Append-only JSONL sink for :class:`QueryRecord`s (one object per line)."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self._path.open("w", encoding="utf-8")

    def write(self, record: QueryRecord) -> None:
        self._fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> JsonlMetricsWriter:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def aggregate(records: list[QueryRecord]) -> dict[str, float]:
    """Summary stats over a run (accuracy, abstention rate, mean tokens, p50/p95 latency).
    Implemented in Phase 1."""
    raise NotImplementedError


__all__ = ["QueryRecord", "token_f1", "bleu", "JsonlMetricsWriter", "aggregate"]
