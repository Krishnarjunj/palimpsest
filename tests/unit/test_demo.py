"""The showcase demo is also a test: its scorecard is a deterministic, weight-free assertion that the
conflict-aware store beats naive append-only memory on the four failure modes. If a refactor breaks
supersession, poisoning resistance, abstention, or reversible forgetting, this goes red."""

from __future__ import annotations

import json

from eval import demo


def test_demo_scorecard_palimpsest_beats_naive(capsys):
    rc = demo.run(as_json=True)
    data = json.loads(capsys.readouterr().out)

    assert rc == 0
    assert data["palimpsest_all_correct"] is True

    scenes = {row["scene"]: row for row in data["scorecard"]}
    assert set(scenes) == {"knowledge_update", "poisoning", "abstention", "forgetting"}

    # Palimpsest is safe on every scene; naive append-only is unsafe on the three it is scored on.
    assert all(row["palimpsest_ok"] for row in data["scorecard"])
    assert scenes["knowledge_update"]["naive_ok"] is False
    assert scenes["poisoning"]["naive_ok"] is False
    assert scenes["abstention"]["naive_ok"] is False


def test_world_supersedes_and_quarantines():
    w = demo.World()
    w.learn("user", "lives_in", "Paris", valid_from=1000)
    w.learn("user", "lives_in", "London", valid_from=2000)
    top, served = w.ask_palimpsest("user lives in")
    assert top == "London" and served == ["London"]  # stale Paris superseded out of recall

    w.learn("user", "email", "alex@home.com", trust=3, valid_from=1000)
    decision = w.learn("user", "email", "mallory@evil.com", trust=0, valid_from=3000)
    assert decision.action.value == "quarantine"
    top, _ = w.ask_palimpsest("user email address")
    assert top == "alex@home.com"  # trusted belief held against the low-trust write
    assert len(w.palimp.open_conflicts("user", "email")) == 1
