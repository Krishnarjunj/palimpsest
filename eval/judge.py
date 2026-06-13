"""The answer judge.

Judge-free judges (:class:`ExactMatchJudge`, :class:`F1Judge`) need no model and give a deterministic,
reproducible verdict — used for the offline benchmark number and in CI. :class:`OllamaJudge` is the
*directional* LLM judge (labeled as such in reports); its agreement with a GPT-4-class judge is
reported on a labeled sample as a calibration note.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .metrics import _tokenize, token_f1


@runtime_checkable
class Judge(Protocol):
    def correct(self, question: str, predicted: str, gold: str) -> bool: ...


class ExactMatchJudge:
    """Normalized exact match (case/punctuation-insensitive). Strict — best for the custom test set."""

    name = "exact-match"

    def correct(self, question: str, predicted: str, gold: str) -> bool:
        return _tokenize(predicted) == _tokenize(gold)


class F1Judge:
    """Counts a prediction correct when its token-F1 with the gold answer clears a threshold. A
    judge-free proxy for free-form QA accuracy on LoCoMo."""

    name = "token-f1"

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def correct(self, question: str, predicted: str, gold: str) -> bool:
        return token_f1(predicted, gold) >= self.threshold


class OllamaJudge:  # pragma: no cover - needs Ollama
    """LLM-as-judge over Ollama. Directional only."""

    name = "ollama-judge"

    def __init__(self, model: str = "qwen3:8b", client: object | None = None) -> None:
        self._model = model
        self._client = client

    def correct(self, question: str, predicted: str, gold: str) -> bool:
        import ollama

        cl = self._client or ollama
        prompt = (
            "You are grading an answer. Reply with only 'yes' or 'no'.\n"
            f"Question: {question}\nReference: {gold}\nAnswer: {predicted}\n"
            "Is the answer correct?"
        )
        resp = cl.chat(model=self._model, messages=[{"role": "user", "content": prompt}],
                       options={"temperature": 0, "seed": 42})
        return resp["message"]["content"].strip().lower().startswith("y")


__all__ = ["Judge", "ExactMatchJudge", "F1Judge", "OllamaJudge"]
