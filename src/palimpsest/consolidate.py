"""Idempotent episodic → semantic consolidation.

For each unprocessed episode: extract → to_candidates → conflict.ingest → mark processed *after*
ingest (so a crash re-ingests and the conflict layer dedupes). A checkpoint records the cursor and
per-episode dispositions so a run can be replayed and diffed — catching a summary that silently drops
facts. Because episodes are never destroyed, the entire semantic store is rebuildable from them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .conflict import PolicyConfig
from .ports import Classifier, Clock, Embedder
from .store import Store

_DEFAULT_POLICY = PolicyConfig()


@dataclass(slots=True)
class ConsolidationCheckpoint:
    run_id: str
    cursor: int = 0
    dispositions: dict[int, str] = field(default_factory=dict)
    vocab_version: int = 1
    embed_backend: str = "nomic-embed-text"


@dataclass(slots=True)
class ConsolidationReport:
    checkpoint: ConsolidationCheckpoint
    processed: int = 0
    ingested: int = 0


def consolidate(
    store: Store,
    *,
    extractor: object,
    embedder: Embedder,
    classifier: Classifier,
    clock: Clock,
    policy: PolicyConfig = _DEFAULT_POLICY,
    dry_run: bool = False,
) -> ConsolidationReport:
    """Process unprocessed episodes into semantic facts. Idempotent and crash-safe."""
    raise NotImplementedError


def diff_checkpoints(a: ConsolidationCheckpoint, b: ConsolidationCheckpoint) -> dict[int, tuple[str, str]]:
    """Per-episode disposition differences between two runs (guards against silent fact loss)."""
    raise NotImplementedError


__all__ = ["ConsolidationCheckpoint", "ConsolidationReport", "consolidate", "diff_checkpoints"]
