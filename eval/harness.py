"""The shared answerer seam.

Every baseline implements :class:`MemoryProvider` (ingest the conversation, then produce a context
block for a question). The *same* answerer turns (question, context) into a prediction, so the only
thing that differs across baselines is the context — which is what makes "lift over baseline" fair.

Two answerers ship:

* :func:`extractive_answerer` — deterministic and weight-free: it returns the context line that most
  overlaps the question, or abstains on empty context. This lets the harness produce a real,
  reproducible, judge-free number with **no LLM at all** (the floor configuration, and the one CI and
  the offline benchmark run use).
* :func:`make_ollama_answerer` — the production LLM answerer (lazy ``ollama`` import). Same signature,
  so swapping it in is one argument to the run driver.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .metrics import token_f1


@runtime_checkable
class MemoryProvider(Protocol):
    """A memory strategy under test."""

    name: str

    def reset(self) -> None: ...

    def ingest(self, text: str, *, occurred_at: int | None = None, source: str | None = None) -> None: ...

    def ingest_batch(self, turns: list[tuple[str, int | None, str | None]]) -> None:
        """Ingest a group of ``(text, occurred_at, source)`` turns. Optional: providers whose ingest is
        cheap may just loop :meth:`ingest`; the conflict-aware provider extracts the *whole group in one
        LLM call*, which is what makes a long-haystack benchmark tractable. The run driver falls back to
        per-turn :meth:`ingest` when a provider does not implement this."""

    def context(self, query: str, *, as_of: int | None = None, k: int = 5) -> tuple[str, list[int]]:
        """Return ``(context_block, retrieved_ids)`` for the answerer."""


@dataclass(slots=True)
class AnswerResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    abstained: bool = False


#: An answerer maps ``(question, context_block)`` to an :class:`AnswerResult`.
Answerer = Callable[[str, str], AnswerResult]


def extractive_answerer(question: str, context: str) -> AnswerResult:
    """Weight-free answerer: return the context line with the highest token-overlap with the
    question; abstain when the context is empty (so abstention propagates honestly into the metrics)."""
    lines = [ln.strip() for ln in context.splitlines() if ln.strip()]
    if not lines:
        return AnswerResult(text="", prompt_tokens=len(context.split()), abstained=True)
    best = max(lines, key=lambda ln: (token_f1(ln, question), -len(ln)))
    return AnswerResult(
        text=best,
        prompt_tokens=len(context.split()),
        completion_tokens=len(best.split()),
        abstained=False,
    )


def make_ollama_answerer(model: str = "qwen2.5:3b", client: object | None = None) -> Answerer:  # pragma: no cover - needs Ollama
    """Factory for the production LLM answerer. Lazy-imports ``ollama``; cassette-backed in tests."""

    _PROMPT = (
        "Answer the question using ONLY the context. If the context does not contain the answer, "
        "reply exactly 'unknown'. Be concise.\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

    def _answer(question: str, context: str) -> AnswerResult:
        import ollama

        cl = client or ollama
        resp = cl.chat(
            model=model,
            messages=[{"role": "user", "content": _PROMPT.format(context=context, question=question)}],
            options={"temperature": 0, "seed": 42},
        )
        text = resp["message"]["content"].strip()
        return AnswerResult(
            text=text,
            prompt_tokens=int(resp.get("prompt_eval_count", 0)),
            completion_tokens=int(resp.get("eval_count", 0)),
            abstained=text.lower() == "unknown",
        )

    return _answer


def answer(question: str, context: str, *, answerer: Answerer | None = None) -> AnswerResult:
    """Dispatch to ``answerer`` (defaults to the weight-free extractive answerer)."""
    return (answerer or extractive_answerer)(question, context)


__all__ = [
    "MemoryProvider",
    "AnswerResult",
    "Answerer",
    "extractive_answerer",
    "make_ollama_answerer",
    "answer",
]
