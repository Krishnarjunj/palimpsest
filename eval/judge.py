"""The answer judge.

A judge decides whether a prediction matches the gold answer. Local-judge verdicts are *directional*
(labeled as such in reports); the strongest available local model is used and its agreement with a
GPT-4-class judge is reported on a labeled sample as a calibration note. Implemented in Phase 1,
cassette-backed in tests.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Judge(Protocol):
    def correct(self, question: str, predicted: str, gold: str) -> bool: ...


class ExactMatchJudge:
    """Normalized exact-match — judge-free, used for the custom test set and as a cheap CI default."""

    name = "exact-match"

    def correct(self, question: str, predicted: str, gold: str) -> bool:
        raise NotImplementedError


class OllamaJudge:
    """LLM-as-judge over Ollama. Directional only."""

    name = "ollama-judge"

    def __init__(self, model: str = "qwen3:8b", client: object | None = None) -> None:
        self._model = model
        self._client = client

    def correct(self, question: str, predicted: str, gold: str) -> bool:
        raise NotImplementedError


__all__ = ["Judge", "ExactMatchJudge", "OllamaJudge"]
