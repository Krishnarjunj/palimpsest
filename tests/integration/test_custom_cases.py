"""The custom reconciliation cases, as a CI gate — every judge-free case must pass exactly.

These are the differentiator's evidence: weight-free, deterministic, and asserting on the *write* path
(what got reconciled), which the retrieval benchmarks never test."""

from __future__ import annotations

import pytest
from eval.cases import load_cases, run_case

_CASES = load_cases()


def test_cases_are_discovered():
    # Guard against a silently-empty suite (a glob miss would make every parametrized test vanish).
    names = {c.name for c in _CASES}
    assert {"supersession_basic", "poisoning_resisted", "bitemporal_time_travel"} <= names


@pytest.mark.parametrize("case", _CASES, ids=[c.name for c in _CASES])
def test_custom_case_passes(case):
    result = run_case(case)
    assert result.passed, f"{case.name}: {result.failures}"
