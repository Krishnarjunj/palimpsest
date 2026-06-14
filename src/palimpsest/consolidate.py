"""Idempotent episodic → semantic consolidation.

For each unprocessed episode: extract → to_candidates → conflict.ingest → mark processed *after*
ingest (so a crash re-ingests and the conflict layer dedupes). A checkpoint records the cursor and
per-episode dispositions so a run can be replayed and diffed — catching a summary that silently drops
facts. Because episodes are never destroyed, the entire semantic store is rebuildable from them.

The ``extractor`` is injected (``text -> list[FactDraft]``): production wires ``extract.extract`` (the
local LLM); tests inject a deterministic one. So this module — the loop, the idempotency, the
checkpoint diff — is unit-tested with no weights.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from . import conflict
from .conflict import PolicyConfig
from .extract import to_candidates
from .ports import Classifier, Clock, Embedder, FactDraft
from .store import Store

_DEFAULT_POLICY = PolicyConfig()

#: A free-text → drafts extractor (the seam shared with :class:`~palimpsest.service.MemoryService`).
Extractor = Callable[[str], list[FactDraft]]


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
    extractor: Extractor,
    embedder: Embedder,
    classifier: Classifier,
    clock: Clock,
    policy: PolicyConfig = _DEFAULT_POLICY,
    dry_run: bool = False,
) -> ConsolidationReport:
    """Process unprocessed episodes into semantic facts. Idempotent and crash-safe: an episode is
    marked processed only *after* its facts are ingested, and the conflict layer dedupes a replay."""
    checkpoint = ConsolidationCheckpoint(
        run_id=f"run-{clock.now_ms()}", embed_backend=getattr(embedder, "name", "unknown")
    )
    report = ConsolidationReport(checkpoint=checkpoint)
    for episode in store.unprocessed_episodes():
        drafts = extractor(episode.content)
        for draft in drafts:
            if draft.occurred_at is None:
                draft.occurred_at = episode.occurred_at
            if draft.episode_id is None:
                draft.episode_id = episode.id
        report.processed += 1
        checkpoint.cursor = episode.id or checkpoint.cursor
        if dry_run:
            checkpoint.dispositions[episode.id] = f"would_ingest:{len(drafts)}"
            continue
        candidates = to_candidates(drafts, embedder)
        decisions = conflict.ingest(store, candidates, classifier=classifier, clock=clock, policy=policy)
        report.ingested += len(decisions)
        checkpoint.dispositions[episode.id] = ",".join(sorted(d.action.value for d in decisions)) or "empty"
        store.mark_episode_processed(episode.id)  # AFTER ingest — a crash before this re-ingests safely
    return report


def diff_checkpoints(a: ConsolidationCheckpoint, b: ConsolidationCheckpoint) -> dict[int, tuple[str, str]]:
    """Per-episode disposition differences between two runs (guards against silent fact loss)."""
    episode_ids = set(a.dispositions) | set(b.dispositions)
    return {
        episode_id: (a.dispositions.get(episode_id, "absent"), b.dispositions.get(episode_id, "absent"))
        for episode_id in sorted(episode_ids)
        if a.dispositions.get(episode_id) != b.dispositions.get(episode_id)
    }


__all__ = ["ConsolidationCheckpoint", "ConsolidationReport", "Extractor", "consolidate", "diff_checkpoints"]
