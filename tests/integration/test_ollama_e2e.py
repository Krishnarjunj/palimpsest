"""Weight-backed end-to-end smoke — the one test that proves the *real* model path, not a fake.

It runs only when a local Ollama with ``nomic-embed-text`` is reachable on :11434; otherwise it skips
(so CI, which has no Ollama, stays green). What it proves that the fakes cannot: real semantic recall —
a question retrieves the right belief by *meaning*, not lexical overlap, through the production
``NomicOllamaBackend`` whose Ollama call is otherwise ``pragma``-gated.

Bring the path up with ``scripts/setup_ollama.sh`` (or ``brew install ollama && ollama serve &&
ollama pull nomic-embed-text``), then ``uv run pytest tests/integration/test_ollama_e2e.py -v``.
"""

from __future__ import annotations

import json
import urllib.request

import pytest


def _ollama_has(model: str = "nomic-embed-text") -> bool:
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as response:
            tags = json.load(response)
    except Exception:
        return False
    names = [m.get("name", "") for m in tags.get("models", [])]
    return any(model in name for name in names)


pytestmark = pytest.mark.skipif(not _ollama_has(), reason="needs a local Ollama with nomic-embed-text")


def test_real_nomic_embeddings_give_semantic_recall():  # pragma: no cover - only runs with Ollama
    from fakes import FixedClock, StubClassifier
    from palimpsest.embed import EMBED_DIM, NomicOllamaBackend
    from palimpsest.service import MemoryService
    from palimpsest.store import Store

    embedder = NomicOllamaBackend()
    vector = embedder.embed_query("where does the user live")
    assert len(list(vector)) == EMBED_DIM  # real 768-dim nomic embedding

    store = Store(":memory:", dim=embedder.dim, vec_enabled=False)
    service = MemoryService(
        store, embedder=embedder, classifier=StubClassifier(), clock=FixedClock(1_700_000_000_000)
    )
    service.update(entity_id="user", attribute="lives_in", value="Paris")
    service.update(entity_id="user", attribute="has_pet", value="a golden retriever named Max")

    # A paraphrased question with little lexical overlap — only real embeddings retrieve this.
    recalled = service.recall("Which city is the user based in?")
    assert recalled["status"] == "ok" and recalled["answer"] == "Paris"
