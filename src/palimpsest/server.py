"""MCP server: the whole memory layer as six tools.

Uses the official ``mcp.server.fastmcp.FastMCP``, stdio by default (``--http`` for streamable-http).
A startup ``assert_compatible`` guard fails fast on an embedder/store dimension mismatch. Each tool's
docstring spells out the bitemporal ``as_of`` semantics — the docstring is the only thing the calling
LLM sees.

``mcp`` is an optional dependency (the ``mcp`` extra), imported lazily inside :func:`build_server` so
the rest of the package stays importable without it.

Tools:
    remember(text, source?)            -> ingest free text as episodic + consolidate
    recall(query, as_of?, k?)          -> ranked facts or an explicit "unknown"
    update(entity, attribute, value)   -> targeted reconciliation of one slot
    forget(id | criteria, mode)        -> soft (archive) or hard (purge); exactly one selector
    conflicts()                        -> open review surface
    timeline(entity, attribute)        -> full bitemporal history of a slot
"""

from __future__ import annotations

import argparse


def build_server(db_path: str = "palimpsest.db"):  # pragma: no cover - exercised via integration
    """Construct and return a configured FastMCP server. Imports ``mcp`` lazily."""
    raise NotImplementedError


def main() -> None:  # pragma: no cover - process entry point
    """Console-script entry point (``palimpsest``). Parses ``--db`` / ``--http`` and serves."""
    parser = argparse.ArgumentParser(prog="palimpsest", description="Palimpsest MCP memory server")
    parser.add_argument("--db", default="palimpsest.db", help="SQLite store path")
    parser.add_argument("--http", action="store_true", help="serve streamable-http instead of stdio")
    parser.parse_args()
    raise NotImplementedError


__all__ = ["build_server", "main"]
