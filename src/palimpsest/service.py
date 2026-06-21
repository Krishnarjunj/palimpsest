"""The application service — the whole memory layer as six operations, behind one object.

``server.py`` is a thin FastMCP adapter over this; nothing here imports ``mcp``, so the service is
unit-tested with injected fakes (no MCP, no weights). This is also where the **boundary discipline**
lives: time is integer epoch-ms everywhere inside the engine, and *only here* is it rendered to / parsed
from ISO-8601 — the format an MCP client and a human actually see.

The six operations mirror the committed tool surface:

* ``remember(text)``  — ingest free text as an episode *and* reconcile the facts it states
* ``recall(query)``   — the current belief(s), or an explicit ``"unknown"`` (never a guess)
* ``update(...)``     — reconcile one structured fact (the weight-free write path)
* ``forget(...)``     — reversible decay / archive / restore, or opt-in purge / redact
* ``conflicts()``     — the open review surface
* ``timeline(...)``   — the full bitemporal history of a slot
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from . import conflict, versioning
from . import forget as _forget
from .conflict import PolicyConfig
from .extract import to_candidates
from .forget import DecayPolicy
from .ports import (
    DISPLAY_INF_ISO,
    INF,
    CandidateFact,
    Classifier,
    Clock,
    Embedder,
    Episode,
    Fact,
    FactDraft,
    SystemClock,
)
from .recall import RecallConfig
from .recall import recall as _recall
from .store import Store

#: A free-text → drafts extractor. Production wires the local LLM (``extract.extract``); tests inject a
#: deterministic one. ``remember`` needs it; the other five operations do not.
Extractor = Callable[[str], list[FactDraft]]


def _to_iso(ms: int) -> str:
    """Render epoch-ms as ISO-8601 at the boundary; the open-bound sentinel becomes the display ∞."""
    if ms >= INF:
        return DISPLAY_INF_ISO
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_ms(value: str | int | None) -> int | None:
    """Parse an ISO-8601 string (or pass an int through) to epoch-ms; ``None`` stays ``None``."""
    if value is None or isinstance(value, int):
        return value
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return int(datetime.fromisoformat(text).timestamp() * 1000)


def _fact_view(fact: Fact) -> dict:
    return {
        "id": fact.id,
        "entity_id": fact.entity_id,
        "attribute": fact.attribute,
        "value": fact.value if fact.value is not None else fact.value_num,
        "status": fact.status.value,
        "confidence": fact.confidence,
        "trust_level": fact.trust_level,
        "valid_from": _to_iso(fact.valid_from),
        "valid_to": _to_iso(fact.valid_to),
        "recorded_at": _to_iso(fact.recorded_at),
        "superseded_at": _to_iso(fact.superseded_at),
    }


class MemoryService:
    """The injected, MCP-free core behind the server. Construct with a :class:`~palimpsest.store.Store`
    plus an embedder and classifier (and, for ``remember``, an extractor)."""

    def __init__(
        self,
        store: Store,
        *,
        embedder: Embedder,
        classifier: Classifier,
        extractor: Extractor | None = None,
        clock: Clock | None = None,
        policy: PolicyConfig | None = None,
        decay_policy: DecayPolicy | None = None,
        recall_config: RecallConfig | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._classifier = classifier
        self._extractor = extractor
        self._clock = clock or SystemClock()
        self._policy = policy or PolicyConfig()
        self._decay_policy = decay_policy or DecayPolicy()
        self._recall_config = recall_config or RecallConfig()

    # -- 1. remember -------------------------------------------------------------------------------

    def remember(self, text: str, *, source: str | None = None, occurred_at: str | int | None = None) -> dict:
        """Store ``text`` as an (append-only, never-decayed) episode and reconcile the facts it states.
        Needs an extractor — production wires the local LLM; use :meth:`update` for a structured write."""
        if self._extractor is None:
            raise RuntimeError("remember() needs an extractor (the local LLM in production); use update() instead")
        now = self._clock.now_ms()
        occurred = _to_ms(occurred_at) if occurred_at is not None else now
        episode_id = self._store.add_episode(
            Episode(kind="message", content=text, occurred_at=occurred, recorded_at=now, metadata=None, external_id=None)
        )
        drafts = self._extractor(text)
        for draft in drafts:
            if draft.occurred_at is None:
                draft.occurred_at = occurred
            if source is not None and draft.source is None:
                draft.source = source
            if draft.episode_id is None:
                draft.episode_id = episode_id
        candidates = to_candidates(drafts, self._embedder)
        decisions = conflict.ingest(
            self._store, candidates, classifier=self._classifier, clock=self._clock, policy=self._policy
        )
        return {
            "episode_id": episode_id,
            "facts": [self._decision_view(c, d) for c, d in zip(candidates, decisions, strict=True)],
        }

    # -- 2. recall ---------------------------------------------------------------------------------

    def recall(self, query: str, *, as_of: str | int | None = None, k: int = 5) -> dict:
        """The current belief(s) for ``query``; ``status == "unknown"`` (no facts) when nothing clears
        the abstention threshold. ``as_of`` is an ISO-8601 world-time for a bitemporal read."""
        result = _recall(
            self._store, self._embedder, query, as_of=_to_ms(as_of), k=k, clock=self._clock,
            config=self._recall_config,
        )
        facts = [self._scored_view(s) for s in result.scored] if result.is_known else []
        return {"status": result.status, "query": query, "answer": facts[0]["value"] if facts else None, "facts": facts}

    # -- 3. update ---------------------------------------------------------------------------------

    def update(
        self,
        *,
        entity_id: str,
        attribute: str,
        value: str | None = None,
        value_num: float | None = None,
        trust_level: int = 0,
        confidence: float | None = None,
        occurred_at: str | int | None = None,
        source: str | None = None,
        polarity: str = "affirm",
    ) -> dict:
        """Reconcile one structured fact through the conflict policy (supersede / quarantine / merge /
        skip / coexist / retract). The weight-free write path — no extractor needed."""
        surface = f"{entity_id} {attribute} {value if value is not None else value_num}"
        candidate = CandidateFact(
            entity_id=entity_id, attribute=attribute, embedding=self._embedder.embed_documents([surface])[0],
            value=value, value_num=value_num, trust_level=trust_level, confidence=confidence,
            polarity=polarity, source=source, surface_form=surface, occurred_at=_to_ms(occurred_at),
        )
        decision = conflict.ingest_fact(
            self._store, candidate, classifier=self._classifier, clock=self._clock, policy=self._policy
        )
        view = self._decision_view(candidate, decision)
        view["conflict_opened"] = decision.action.value == "quarantine"
        return view

    # -- 4. forget ---------------------------------------------------------------------------------

    def forget(
        self,
        *,
        mode: str = "decay",
        fact_id: int | None = None,
        entity_id: str | None = None,
        dry_run: bool = True,
        reason: str = "mcp",
    ) -> dict:
        """Reversible by default. ``mode``: ``decay`` (policy scan, ``dry_run`` first), ``archive`` /
        ``restore`` (soft, by ``fact_id``), or ``purge`` / ``redact`` (irreversible — both require
        ``DecayPolicy.allow_hard_purge``)."""
        if mode == "decay":
            report = _forget.run_decay(self._store, self._decay_policy, clock=self._clock, dry_run=dry_run)
            return {
                "mode": "decay", "dry_run": report.dry_run, "archived_ids": report.archived_ids,
                "reasons": {str(k): v for k, v in report.reasons.items()},
            }
        if mode == "archive":
            _forget.archive(self._store, fact_id, clock=self._clock, reason=reason)
            return {"mode": "archive", "fact_id": fact_id}
        if mode == "restore":
            _forget.restore(self._store, fact_id, clock=self._clock, reason=reason)
            return {"mode": "restore", "fact_id": fact_id}
        if mode == "purge":
            self._require_hard_purge()
            _forget.purge(self._store, fact_id, clock=self._clock, reason=reason)
            return {"mode": "purge", "fact_id": fact_id}
        if mode == "redact":
            self._require_hard_purge()
            removed = _forget.redact(self._store, entity_id=entity_id, clock=self._clock, reason=reason)
            return {"mode": "redact", "entity_id": entity_id, "removed": removed}
        raise ValueError(f"unknown forget mode {mode!r}")

    def _require_hard_purge(self) -> None:
        if not self._decay_policy.allow_hard_purge:
            raise PermissionError("purge/redact are irreversible and require DecayPolicy.allow_hard_purge")

    # -- 5. conflicts ------------------------------------------------------------------------------

    def conflicts(self, *, entity_id: str | None = None, attribute: str | None = None) -> dict:
        """The open review surface — writes quarantined because they could not safely auto-apply."""
        rows = conflict.conflicts(self._store, entity_id, attribute)
        return {"conflicts": [self._conflict_view(c) for c in rows]}

    # -- 6. timeline -------------------------------------------------------------------------------

    def timeline(self, entity_id: str, attribute: str) -> dict:
        """The full bitemporal version history of a slot (every status), with ISO-8601 bounds."""
        versions = [_fact_view(f) for f in versioning.timeline(self._store, entity_id, attribute)]
        return {"entity_id": entity_id, "attribute": attribute, "versions": versions}

    # -- views -------------------------------------------------------------------------------------

    def _decision_view(self, candidate: CandidateFact, decision: conflict.Decision) -> dict:
        return {
            "action": decision.action.value, "reason": decision.reason_code,
            "entity_id": candidate.entity_id, "attribute": candidate.attribute, "value": candidate.value,
        }

    def _scored_view(self, scored) -> dict:
        view = _fact_view(scored.fact)
        view["similarity"] = round(scored.similarity, 6)
        view["score"] = round(scored.composite or 0.0, 6)
        return view

    def _conflict_view(self, c) -> dict:
        return {
            "id": c.id, "entity_id": c.entity_id, "attribute": c.attribute, "label": c.label,
            "detail": c.detail, "incumbent_fact_id": c.incumbent_fact_id,
            "candidate_fact_id": c.candidate_fact_id, "created_at": _to_iso(c.created_at), "state": c.state.value,
        }


__all__ = ["MemoryService", "Extractor"]
