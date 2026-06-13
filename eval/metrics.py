"""Per-query metrics: correctness scoring (token-F1 / BLEU) + a JSONL record with tokens & latency.

The JSONL schema (one object per query) is the contract for everything downstream (report tables,
ablation deltas, cost-quality scatter):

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

``token_f1`` / ``bleu`` are pure and deterministic; ``aggregate`` reports accuracy and cost side by
side, because a memory system is judged on tokens/query and latency as much as on accuracy.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9]+")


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
    """Lowercase and split on runs of alphanumerics (punctuation and case are dropped)."""
    return _TOKEN_RE.findall(text.lower())


def token_f1(predicted: str, gold: str) -> float:
    """SQuAD-style token-overlap F1 between prediction and reference (multiset intersection)."""
    pt, gt = _tokenize(predicted), _tokenize(gold)
    if not pt and not gt:
        return 1.0
    if not pt or not gt:
        return 0.0
    overlap = Counter(pt) & Counter(gt)
    same = sum(overlap.values())
    if same == 0:
        return 0.0
    precision = same / len(pt)
    recall = same / len(gt)
    return 2 * precision * recall / (precision + recall)


def bleu(predicted: str, gold: str, *, max_n: int = 4) -> float:
    """A small smoothed sentence-BLEU (geometric mean of 1..max_n-gram precisions, +1 smoothing, with
    a brevity penalty). Deterministic; a coarse fluency signal alongside F1."""
    p, r = _tokenize(predicted), _tokenize(gold)
    if not p or not r:
        return 0.0
    import math

    log_sum = 0.0
    for n in range(1, max_n + 1):
        p_ngrams = Counter(tuple(p[i:i + n]) for i in range(len(p) - n + 1))
        r_ngrams = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        overlap = sum((p_ngrams & r_ngrams).values())
        total = max(1, sum(p_ngrams.values()))
        # +1 smoothing keeps higher-order precisions from zeroing the whole score on short strings.
        log_sum += math.log((overlap + 1) / (total + 1))
    geo_mean = math.exp(log_sum / max_n)
    brevity = 1.0 if len(p) >= len(r) else math.exp(1 - len(r) / len(p))
    return brevity * geo_mean


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    rank = max(0, min(len(sorted_vals) - 1, round(pct / 100.0 * (len(sorted_vals) - 1))))
    return sorted_vals[rank]


def aggregate(records: list[QueryRecord]) -> dict[str, float]:
    """Run-level summary: accuracy, mean F1, abstention rate, mean tokens, and p50/p95 latency."""
    n = len(records)
    if n == 0:
        return {
            "n": 0, "accuracy": 0.0, "mean_f1": 0.0, "abstention_rate": 0.0,
            "mean_total_tokens": 0.0, "p50_e2e_ms": 0.0, "p95_e2e_ms": 0.0,
        }
    latencies = sorted(r.e2e_ms for r in records)
    return {
        "n": float(n),
        "accuracy": sum(r.correct for r in records) / n,
        "mean_f1": sum(r.f1 for r in records) / n,
        "abstention_rate": sum(r.abstained for r in records) / n,
        "mean_total_tokens": sum(r.total_tokens for r in records) / n,
        "p50_e2e_ms": _percentile(latencies, 50),
        "p95_e2e_ms": _percentile(latencies, 95),
    }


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


__all__ = ["QueryRecord", "token_f1", "bleu", "aggregate", "JsonlMetricsWriter"]
