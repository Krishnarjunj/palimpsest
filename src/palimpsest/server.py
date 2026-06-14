"""MCP server: the whole memory layer as six tools.

A thin FastMCP adapter over :class:`~palimpsest.service.MemoryService` — all the logic (and its tests)
live there, MCP-free. ``mcp`` is an optional dependency (the ``mcp`` extra), imported lazily inside
:func:`build_server`, so importing this module needs no MCP stack and the rest of the package stays
weight- and transport-agnostic. Each tool's docstring is the only thing the calling LLM sees, so it
spells out the contract (ISO-8601 times, the explicit ``unknown`` on abstention, opt-in hard delete).

Tools (the committed surface):
    remember(text, source?, occurred_at?)    -> store free text as an episode + reconcile its facts
    recall(query, as_of?, k?)                 -> the current belief(s), or an explicit "unknown"
    update(entity_id, attribute, value, ...)  -> reconcile one structured fact
    forget(mode, fact_id?, entity_id?, ...)   -> reversible decay/archive/restore; opt-in purge/redact
    conflicts(entity_id?, attribute?)         -> the open review surface
    timeline(entity_id, attribute)            -> the full bitemporal history of a slot
"""

from __future__ import annotations

import argparse


def build_server(service=None, *, db_path: str = "palimpsest.db", name: str = "palimpsest"):  # pragma: no cover - needs the mcp extra
    """Construct and return a configured ``FastMCP`` server whose six tools delegate to ``service``
    (a :class:`~palimpsest.service.MemoryService`; built from ``db_path`` if not supplied). Imports
    ``mcp`` lazily so the package stays importable without the extra."""
    from mcp.server.fastmcp import FastMCP

    if service is None:
        service = _default_service(db_path)

    server = FastMCP(name)

    @server.tool()
    def remember(text: str, source: str | None = None, occurred_at: str | None = None) -> dict:
        """Remember a piece of free text: store it as an append-only episode and reconcile any facts it
        states against existing beliefs. ``occurred_at`` is ISO-8601 world-time (defaults to now)."""
        return service.remember(text, source=source, occurred_at=occurred_at)

    @server.tool()
    def recall(query: str, as_of: str | None = None, k: int = 5) -> dict:
        """Retrieve the current belief(s) for a query. Returns ``status: "unknown"`` with no facts when
        nothing is confident enough — it abstains rather than guessing. ``as_of`` (ISO-8601 world-time)
        gives a time-travel read: the belief as it was true at that moment."""
        return service.recall(query, as_of=as_of, k=k)

    @server.tool()
    def update(
        entity_id: str,
        attribute: str,
        value: str | None = None,
        value_num: float | None = None,
        trust_level: int = 0,
        confidence: float | None = None,
        occurred_at: str | None = None,
        source: str | None = None,
        polarity: str = "affirm",
    ) -> dict:
        """Reconcile one structured fact (``entity_id``/``attribute``/``value``). A contradiction either
        supersedes the old belief or — if this source is less trusted — is quarantined for review;
        ``polarity="negate"`` retracts. Higher ``trust_level`` earns the right to override."""
        return service.update(
            entity_id=entity_id, attribute=attribute, value=value, value_num=value_num,
            trust_level=trust_level, confidence=confidence, occurred_at=occurred_at, source=source,
            polarity=polarity,
        )

    @server.tool()
    def forget(mode: str = "decay", fact_id: int | None = None, entity_id: str | None = None, dry_run: bool = True) -> dict:
        """Forget, reversibly by default. ``mode``: ``decay`` (policy scan — ``dry_run`` lists first),
        ``archive``/``restore`` (soft, by ``fact_id``), or ``purge``/``redact`` (irreversible — these
        require the server to be started with hard-purge enabled)."""
        return service.forget(mode=mode, fact_id=fact_id, entity_id=entity_id, dry_run=dry_run)

    @server.tool()
    def conflicts(entity_id: str | None = None, attribute: str | None = None) -> dict:
        """List the open conflicts — writes quarantined because they could not be safely auto-applied
        (e.g. a low-trust source contradicting a trusted belief)."""
        return service.conflicts(entity_id=entity_id, attribute=attribute)

    @server.tool()
    def timeline(entity_id: str, attribute: str) -> dict:
        """The full bitemporal version history of a slot: every value it has held, with world-time
        (``valid_*``) and system-time (``recorded_at``/``superseded_at``) bounds in ISO-8601."""
        return service.timeline(entity_id, attribute)

    return server


def _default_service(db_path: str):  # pragma: no cover - needs Ollama + the nli extra
    """The production service: nomic embeddings + DeBERTa NLI over a file-backed store. A startup
    ``assert_compatible`` guard fails fast on an embedder/store dimension mismatch."""
    from .embed import NomicOllamaBackend, assert_compatible
    from .extract import extract
    from .nli import DebertaNliClassifier
    from .service import MemoryService
    from .store import Store

    embedder = NomicOllamaBackend()
    store = Store(db_path, dim=embedder.dim)
    assert_compatible(embedder.dim, store.dim)
    return MemoryService(
        store, embedder=embedder, classifier=DebertaNliClassifier(), extractor=extract
    )


def main() -> None:  # pragma: no cover - process entry point
    """Console-script entry point (``palimpsest``). Parses ``--db`` / ``--http`` and serves stdio."""
    parser = argparse.ArgumentParser(prog="palimpsest", description="Palimpsest MCP memory server")
    parser.add_argument("--db", default="palimpsest.db", help="SQLite store path")
    parser.add_argument("--http", action="store_true", help="serve streamable-http instead of stdio")
    args = parser.parse_args()
    server = build_server(db_path=args.db)
    server.run(transport="streamable-http" if args.http else "stdio")


__all__ = ["build_server", "main"]
