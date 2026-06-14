"""The NLI gold-set statistical gate — runs the real DeBERTa head over the labeled gold set and holds
it to ≥0.85 accuracy and ≥0.90 contradiction-recall, reporting the Wilson interval.

This is the one test that loads weights, so it is marked ``weights`` (and ``statistical``) and skips
wherever ``torch`` is absent — which is exactly CI, where the ``nli`` extra is never installed. Run it
locally with the extra installed:  ``pytest -m weights tests/integration/test_nli_gold.py -s``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="NLI gold-set test needs the 'nli' extra (torch/transformers)")

pytestmark = [pytest.mark.weights, pytest.mark.statistical]


def test_nli_head_meets_bar():  # pragma: no cover - only runs with weights installed
    from eval.nli_eval import evaluate, load_gold

    from palimpsest.nli import DebertaNliClassifier

    report = evaluate(DebertaNliClassifier(), load_gold())
    print("\nNLI gold-set report:", report)
    assert report["accuracy"] >= 0.85, report
    assert report["contradiction_recall"] >= 0.90, report
