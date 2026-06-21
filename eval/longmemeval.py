"""LongMemEval_S loader.

LongMemEval is the benchmark that actually scores the differentiator: its ``knowledge-update`` and
``temporal-reasoning`` question types reward a memory that reconciles writes, not just one that
retrieves. Unlike LoCoMo (one conversation with many QAs), each LongMemEval item is one *question* with
its own haystack of dated sessions — so a "sample" here carries exactly one QA. The loader flattens the
haystack into dated turns and shapes each item as a ``sample_id`` / ``turns`` / ``qa`` record, which is
deliberately the same shape :class:`~eval.locomo.LocomoSample` exposes, so ``eval.run.run_benchmark``
and :func:`eval.locomo.iter_questions` consume it unchanged.

The dataset JSON lives under ``data/longmemeval/`` (gitignored; fetched by
``scripts/download_longmemeval.py``). Unparseable session timestamps fall back to a monotonic
session-indexed clock so ordering and ``as_of`` queries stay well-defined.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_DATA_PATH = Path("data/longmemeval/longmemeval_s.json")
_DAY_MS = 86_400_000

#: The two question types where reconciliation (not just retrieval) is the point — the differentiator.
CATEGORY_KNOWLEDGE_UPDATE = "knowledge-update"
CATEGORY_TEMPORAL = "temporal-reasoning"
DIFFERENTIATOR_CATEGORIES = (CATEGORY_KNOWLEDGE_UPDATE, CATEGORY_TEMPORAL)

# LongMemEval haystack dates look like "2023/05/20 (Sat) 02:21"; also accept ISO and date-only.
_DT_FORMATS = ("%Y/%m/%d (%a) %H:%M", "%Y/%m/%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d")


@dataclass(slots=True)
class LongMemTurn:
    speaker: str
    text: str
    occurred_at: int
    session: int = 0  # session index — batched ingest groups turns within a session, never across


@dataclass(slots=True)
class LongMemSample:
    sample_id: str
    turns: list[LongMemTurn] = field(default_factory=list)
    qa: list[dict] = field(default_factory=list)  # exactly one: {question, answer, category}


def _parse_dt(value: object, fallback_ms: int) -> int:
    if not isinstance(value, str):
        return fallback_ms
    for fmt in _DT_FORMATS:
        try:
            return int(datetime.strptime(value.strip(), fmt).replace(tzinfo=UTC).timestamp() * 1000)
        except ValueError:
            continue
    return fallback_ms


def load_longmemeval(path: str | Path = DEFAULT_DATA_PATH) -> list[LongMemSample]:
    """Parse the LongMemEval_S JSON into flattened, dated samples (one QA each)."""
    data = json.loads(Path(path).read_text("utf-8"))
    samples: list[LongMemSample] = []
    for i, item in enumerate(data):
        sample_id = str(item.get("question_id") or item.get("id") or i)
        sessions = item.get("haystack_sessions", []) or []
        dates = item.get("haystack_dates", []) or []
        turns: list[LongMemTurn] = []
        for s_idx, session in enumerate(sessions):
            base = _parse_dt(dates[s_idx] if s_idx < len(dates) else None, fallback_ms=s_idx * _DAY_MS)
            for t_idx, turn in enumerate(session or []):
                turns.append(
                    LongMemTurn(
                        speaker=str(turn.get("role", "")),
                        text=str(turn.get("content", "")),
                        occurred_at=base + t_idx,  # preserve intra-session order
                        session=s_idx,
                    )
                )
        qa = [{
            "question": str(item.get("question", "")),
            "answer": str(item.get("answer", "")),
            "category": str(item.get("question_type", "")),
        }]
        samples.append(LongMemSample(sample_id=sample_id, turns=turns, qa=qa))
    return samples


def iter_questions(samples: Sequence[LongMemSample]) -> Iterator[tuple[str, str, str, str]]:
    """Yield ``(query_id, question, gold, category)`` in a stable order (mirrors ``locomo``)."""
    for sample in samples:
        for j, q in enumerate(sample.qa):
            yield f"{sample.sample_id}::{j}", q["question"], q["answer"], q["category"]


def filter_by_category(
    samples: Sequence[LongMemSample], categories: Sequence[str] = DIFFERENTIATOR_CATEGORIES
) -> list[LongMemSample]:
    """Keep only samples whose (single) question falls in ``categories`` — e.g. the differentiator set."""
    wanted = set(categories)
    return [s for s in samples if s.qa and s.qa[0]["category"] in wanted]


__all__ = [
    "LongMemTurn",
    "LongMemSample",
    "load_longmemeval",
    "iter_questions",
    "filter_by_category",
    "DEFAULT_DATA_PATH",
    "CATEGORY_KNOWLEDGE_UPDATE",
    "CATEGORY_TEMPORAL",
    "DIFFERENTIATOR_CATEGORIES",
]
