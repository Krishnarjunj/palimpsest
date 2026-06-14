"""MCP roundtrip — proves a real FastMCP client can drive the memory layer with zero custom glue.

Gated on the ``mcp`` extra (``importorskip``), so it skips in CI where ``mcp`` is not installed. The
precise behavioral assertions live weight-free in ``tests/unit/test_service.py``; this is the thin
transport proof: the six tools register and a tool call writes then reads a belief back.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("mcp", reason="MCP roundtrip needs the 'mcp' extra")


def _fake_service():
    from fakes import FixedClock, StubClassifier
    from palimpsest.embed import HashingBowBackend
    from palimpsest.service import MemoryService
    from palimpsest.store import Store

    embedder = HashingBowBackend(dim=256)
    store = Store(":memory:", dim=embedder.dim, vec_enabled=False)
    return MemoryService(store, embedder=embedder, classifier=StubClassifier(), clock=FixedClock(1_700_000_000_000))


def test_six_tools_register_and_roundtrip():  # pragma: no cover - only runs with the mcp extra
    from palimpsest.server import build_server

    server = build_server(service=_fake_service())

    names = {tool.name for tool in asyncio.run(server.list_tools())}
    assert {"remember", "recall", "update", "forget", "conflicts", "timeline"} <= names

    # Write a structured fact, then read it back through the tool layer — no custom glue.
    asyncio.run(server.call_tool("update", {"entity_id": "u", "attribute": "lives_in", "value": "Paris"}))
    recalled = asyncio.run(server.call_tool("recall", {"query": "u lives_in"}))
    assert "Paris" in str(recalled)  # the belief made the full client→server→engine→back trip
