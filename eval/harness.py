"""The shared answerer seam.

Every baseline implements :class:`MemoryProvider` (ingest the conversation, then produce a context
block for a question). The *same* ``answer`` function turns (question, context) into a prediction via
the local LLM, so the only thing that differs across baselines is the context — which is what makes
"lift over baseline" a fair claim.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class MemoryProvider(Protocol):
    """A memory strategy under test."""

    name: str

    def reset(self) -> None: ...

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None: ...

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        """Return ``(context_block, retrieved_ids)`` for the answerer."""


@dataclass(slots=True)
class AnswerResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    abstained: bool = False


def answer(question: str, context: str, *, client: object | None = None, model: str = "qwen3:8b") -> AnswerResult:
    """Generate an answer from (question, context) with the shared answerer LLM. Implemented in
    Phase 1; cassette-backed in tests so no weights load in CI."""
    raise NotImplementedError


__all__ = ["MemoryProvider", "AnswerResult", "answer"]
