"""Shared fixtures. Puts ``tests/`` on ``sys.path`` so test modules can ``import fakes`` regardless of
their subdirectory, and configures vcrpy for the replay-only CI default.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

_TESTS_DIR = pathlib.Path(__file__).parent
sys.path.insert(0, str(_TESTS_DIR))
sys.path.insert(0, str(_TESTS_DIR.parent))  # repo root, so `import eval` (the harness) resolves

from fakes import FixedClock, HashEmbedder, StubClassifier  # noqa: E402
from palimpsest.store import Store  # noqa: E402

CASSETTE_DIR = pathlib.Path(__file__).parent / "cassettes"

#: A round, fixed "now" (2023-11-14T22:13:20Z) so time-based assertions read cleanly.
FIXED_NOW_MS = 1_700_000_000_000


@pytest.fixture
def clock() -> FixedClock:
    return FixedClock(FIXED_NOW_MS)


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder(dim=64)


@pytest.fixture
def classifier() -> StubClassifier:
    return StubClassifier()


@pytest.fixture
def store(embedder):
    """An in-memory store on the numpy fallback path (always available, fully deterministic)."""
    s = Store(":memory:", dim=embedder.dim, vec_enabled=False)
    try:
        yield s
    finally:
        s.close()


@pytest.fixture
def store4():
    """A 4-D in-memory store (numpy fallback) for tests that hand-craft separable unit vectors."""
    s = Store(":memory:", dim=4, vec_enabled=False)
    try:
        yield s
    finally:
        s.close()


def vec0_available() -> bool:
    """True when the sqlite-vec extension loads in this environment."""
    s = Store(":memory:", dim=4, vec_enabled=None)
    ok = s.vec_enabled
    s.close()
    return ok


@pytest.fixture(scope="module")
def vcr_config() -> dict:
    return {
        "record_mode": "none",  # CI: a cassette miss is a hard failure; recording is opt-in locally
        "filter_headers": ["authorization", "x-api-key"],
        "match_on": ["method", "scheme", "host", "port", "path", "query", "body"],
    }
