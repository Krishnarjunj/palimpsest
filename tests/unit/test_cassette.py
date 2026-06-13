"""The record-replay cassette: a miss without recording must fail loudly (so weights never load in CI)."""

from __future__ import annotations

import pytest

from _cassette_cache import CassetteMiss, JsonCassette


def test_miss_raises_when_not_recording(tmp_path, monkeypatch):
    monkeypatch.delenv("PALIMPSEST_RECORD", raising=False)
    cas = JsonCassette(tmp_path / "c.json")
    with pytest.raises(CassetteMiss):
        cas.get_or_call({"prompt": "x"}, lambda: {"never": "called"})


def test_record_then_replay(tmp_path, monkeypatch):
    path = tmp_path / "c.json"
    monkeypatch.setenv("PALIMPSEST_RECORD", "1")
    rec = JsonCassette(path)
    calls = {"n": 0}

    def produce():
        calls["n"] += 1
        return {"label": "contradiction"}

    first = rec.get_or_call({"premise": "p", "hypothesis": "h"}, produce)
    assert first == {"label": "contradiction"} and calls["n"] == 1

    # Replay from a fresh instance with recording OFF: same request hits the cassette, fn not called.
    monkeypatch.delenv("PALIMPSEST_RECORD", raising=False)
    replay = JsonCassette(path)
    second = replay.get_or_call({"premise": "p", "hypothesis": "h"}, produce)
    assert second == {"label": "contradiction"} and calls["n"] == 1


def test_digest_is_order_independent(tmp_path, monkeypatch):
    monkeypatch.setenv("PALIMPSEST_RECORD", "1")
    cas = JsonCassette(tmp_path / "c.json")
    cas.get_or_call({"a": 1, "b": 2}, lambda: "v")
    monkeypatch.delenv("PALIMPSEST_RECORD", raising=False)
    # Same dict, keys written in a different order → same canonical digest → a hit.
    assert cas.get_or_call({"b": 2, "a": 1}, lambda: "OTHER") == "v"
