"""LoCoMo loader.

LoCoMo is a long-conversation QA benchmark (single-hop / multi-hop / temporal / open-domain). It is
the *baseline* benchmark — necessary but not sufficient (it does not score knowledge updates). The
loader reads the dataset JSON from ``data/`` (gitignored; fetched by ``scripts/download_locomo.py``)
and flattens it into dated turns + question/answer pairs.

The parser is tolerant of the published ``locomo10.json`` shape: a list of samples, each with a
``conversation`` of ``session_N`` turn-lists (and ``session_N_date_time`` strings) plus a ``qa`` list
of ``{question, answer, category}``. Unparseable session timestamps fall back to a monotonic
session-indexed clock so ordering and ``as_of`` queries stay well-defined.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

DEFAULT_DATA_PATH = Path("data/locomo/locomo10.json")
_DAY_MS = 86_400_000
# A few of the date_time formats LoCoMo uses, e.g. "1:56 pm on 8 May, 2023".
_DT_FORMATS = ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %B %Y", "%d %B, %Y", "%d %B %Y")
_SESSION_RE = re.compile(r"session_(\d+)$")


@dataclass(slots=True)
class LocomoTurn:
    speaker: str
    text: str
    occurred_at: int
    session: int = 0  # session index — batched ingest groups turns within a session, never across


@dataclass(slots=True)
class LocomoSample:
    sample_id: str
    turns: list[LocomoTurn] = field(default_factory=list)
    qa: list[dict] = field(default_factory=list)  # {question, answer, category}


def _parse_dt(value: object, fallback_ms: int) -> int:
    if not isinstance(value, str):
        return fallback_ms
    for fmt in _DT_FORMATS:
        try:
            dt = datetime.strptime(value.strip(), fmt).replace(tzinfo=UTC)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue
    return fallback_ms


def _session_index(key: str) -> int:
    m = _SESSION_RE.match(key)
    return int(m.group(1)) if m else 10_000


def load_locomo(path: str | Path = DEFAULT_DATA_PATH) -> list[LocomoSample]:
    """Parse the LoCoMo JSON into flattened, dated samples."""
    data = json.loads(Path(path).read_text("utf-8"))
    samples: list[LocomoSample] = []
    for i, item in enumerate(data):
        sample_id = str(item.get("sample_id") or item.get("id") or i)
        conv = item.get("conversation", {})
        session_keys = sorted(
            (k for k in conv if _SESSION_RE.match(k) and isinstance(conv[k], list)),
            key=_session_index,
        )
        turns: list[LocomoTurn] = []
        for s_idx, sk in enumerate(session_keys):
            ts = _parse_dt(conv.get(f"{sk}_date_time"), fallback_ms=s_idx * _DAY_MS)
            for t_idx, turn in enumerate(conv[sk]):
                turns.append(
                    LocomoTurn(
                        speaker=str(turn.get("speaker", "")),
                        text=str(turn.get("text", "")),
                        occurred_at=ts + t_idx,  # preserve intra-session order
                        session=s_idx,
                    )
                )
        qa = [
            {
                "question": str(q.get("question", "")),
                "answer": str(q.get("answer", "")),
                "category": str(q.get("category", "")),
            }
            for q in item.get("qa", [])
            if q.get("question")
        ]
        samples.append(LocomoSample(sample_id=sample_id, turns=turns, qa=qa))
    return samples


def iter_questions(samples: list[LocomoSample]) -> Iterator[tuple[str, str, str, str]]:
    """Yield ``(query_id, question, gold, category)`` in a stable order."""
    for sample in samples:
        for j, q in enumerate(sample.qa):
            yield f"{sample.sample_id}::{j}", q["question"], q["answer"], q["category"]


__all__ = ["LocomoTurn", "LocomoSample", "load_locomo", "iter_questions", "DEFAULT_DATA_PATH"]
