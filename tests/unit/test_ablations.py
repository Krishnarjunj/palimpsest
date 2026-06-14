"""Ablation + report — the evidence layer, asserted exactly. Deterministic and weight-free: each
ablation must fail precisely the scenario for the mechanism it removes, controls must pass everywhere,
and the rendered report must carry the deltas and the cost-quality table."""

from __future__ import annotations

from eval.ablations import CONFIGS, run_ablations
from eval.report import ascii_bar, render_report


def test_full_pipeline_passes_every_scenario():
    assert run_ablations().accuracy["full"] == 1.0


def test_each_ablation_fails_its_target_scenario():
    matrix = run_ablations().matrix
    # Reconciliation keeps a superseded fact out of retrieval AND blocks the (newer) poison;
    # naive append fails both by ranking on recency alone.
    assert matrix["no_conflict"]["stale_retrieval"] is False
    assert matrix["no_conflict"]["poisoning"] is False
    # Trust specifically buys poisoning resistance — with it stripped, the poison supersedes.
    assert matrix["no_trust"]["poisoning"] is False
    assert matrix["no_trust"]["stale_retrieval"] is True       # reconciliation still on
    # Abstention buys an honest "unknown" instead of a confident guess.
    assert matrix["no_abstain"]["abstention"] is False


def test_controls_pass_under_every_configuration():
    matrix = run_ablations().matrix
    for config in CONFIGS:
        assert matrix[config]["simple_recall"] is True
        assert matrix[config]["duplicate"] is True


def test_every_component_buys_positive_points():
    deltas = run_ablations().deltas
    assert set(deltas) == {"no_conflict", "no_trust", "no_abstain"}
    assert all(delta > 0 for delta in deltas.values())


def test_ascii_bar_is_proportional():
    assert ascii_bar(0.0, width=10).count("#") == 0
    assert ascii_bar(1.0, width=10) == "#" * 10
    assert 0 < ascii_bar(0.5, width=10).count("#") < 10


def test_render_report_carries_the_evidence():
    report = render_report()
    assert "what each component buys" in report
    assert "stale_retrieval" in report and "poisoning" in report
    assert "+0.400" in report          # reconciliation buys 0.400 (it covers two failure modes)
    assert "+0.200" in report          # trust / abstention each buy 0.200
    assert "naive-rag" in report       # the cost-quality table is included
