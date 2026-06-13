"""Palimpsest — a conflict-aware, bitemporal memory layer for AI agents.

The public surface re-exports the core contract from :mod:`palimpsest.ports` so callers can write
``from palimpsest import Fact, INF`` without reaching into submodules.
"""

from __future__ import annotations

from .ports import (
    INF,
    AuditAction,
    AuditEntry,
    CandidateFact,
    Classifier,
    ClassifierResult,
    Clock,
    Conflict,
    ConflictState,
    Embedder,
    Episode,
    Fact,
    FactDraft,
    FactStatus,
    NliLabel,
    ScoredFact,
    SystemClock,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "INF",
    "AuditAction",
    "AuditEntry",
    "CandidateFact",
    "Classifier",
    "ClassifierResult",
    "Clock",
    "Conflict",
    "ConflictState",
    "Embedder",
    "Episode",
    "Fact",
    "FactDraft",
    "FactStatus",
    "NliLabel",
    "ScoredFact",
    "SystemClock",
]
