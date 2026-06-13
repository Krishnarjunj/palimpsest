"""LoCoMo loader + run driver.

LoCoMo is a long-conversation QA benchmark (single-hop / multi-hop / temporal / open-domain). It is
the *baseline* benchmark — necessary but not sufficient (it does not score knowledge updates). The
loader reads the dataset JSON from ``data/`` (gitignored; fetched by ``scripts/download_locomo.py``)
and yields conversations + question/answer pairs; the run driver feeds them through a provider and the
shared answerer, logging a :class:`~eval.metrics.QueryRecord` per question.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_DATA_PATH = Path("data/locomo/locomo10.json")


@dataclass(slots=True)
class LocomoTurn:
    speaker: str
    text: str
    occurred_at: int


@dataclass(slots=True)
class LocomoSample:
    sample_id: str
    turns: list[LocomoTurn] = field(default_factory=list)
    qa: list[dict] = field(default_factory=list)  # {question, answer, category}


def load_locomo(path: str | Path = DEFAULT_DATA_PATH) -> list[LocomoSample]:
    """Parse the LoCoMo JSON into samples. Implemented in Phase 1."""
    raise NotImplementedError


def iter_questions(samples: list[LocomoSample]) -> Iterator[tuple[str, str, str, str]]:
    """Yield ``(sample_id, question, gold, category)`` in a stable order. Implemented in Phase 1."""
    raise NotImplementedError


__all__ = ["LocomoTurn", "LocomoSample", "load_locomo", "iter_questions", "DEFAULT_DATA_PATH"]
