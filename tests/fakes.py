"""Deterministic test doubles for the injected protocols.

These let the deterministic core be unit-tested with exact ``assert ==``: no wall clock, no model
weights, no network. They satisfy the :mod:`palimpsest.ports` protocols structurally.
"""

from __future__ import annotations

import hashlib

import numpy as np

from palimpsest.ports import ClassifierResult, NliLabel, Vector


class FixedClock:
    """A :class:`~palimpsest.ports.Clock` frozen at a chosen epoch-ms, advanceable on demand."""

    def __init__(self, t: int = 1_000_000_000_000) -> None:
        self._t = t

    def now_ms(self) -> int:
        return self._t

    def set(self, t: int) -> None:
        self._t = t

    def advance(self, dt_ms: int) -> FixedClock:
        self._t += dt_ms
        return self


class HashEmbedder:
    """A deterministic :class:`~palimpsest.ports.Embedder`.

    Each text maps to a fixed unit vector via a sha256-seeded RNG, so identical text yields an
    identical vector (cosine distance 0) and tests can assert exact retrieval order. The fake is
    prefix-free on purpose: ``embed_query(x) == embed_documents([x])[0]``, which makes
    "query equals stored doc" produce distance 0.
    """

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _vec(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(self._dim).astype(np.float32)
        norm = float(np.linalg.norm(v)) or 1.0
        return v / norm

    def embed_documents(self, texts) -> list[Vector]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> Vector:
        return self._vec(text)


class StubClassifier:
    """A scripted :class:`~palimpsest.ports.Classifier`.

    Returns ``default`` unless a ``(premise, hypothesis)`` pair is found in ``table``. Use it to drive
    the conflict-decision tests deterministically without the NLI head.
    """

    def __init__(
        self,
        default: ClassifierResult | None = None,
        table: dict[tuple[str, str], ClassifierResult] | None = None,
    ) -> None:
        self._default = default or ClassifierResult(NliLabel.NEUTRAL, score=0.90, margin=0.50)
        self._table = table or {}

    def set(self, premise: str, hypothesis: str, result: ClassifierResult) -> None:
        self._table[(premise, hypothesis)] = result

    def classify(self, premise: str, hypothesis: str) -> ClassifierResult:
        return self._table.get((premise, hypothesis), self._default)


__all__ = ["FixedClock", "HashEmbedder", "StubClassifier"]
