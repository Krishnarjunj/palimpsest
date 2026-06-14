"""Statistical validation of the NLI edge against a labeled gold set.

The conflict policy is only as trustworthy as the contradiction signal it consumes, so the NLI head is
held to a bar — **≥0.85 accuracy and ≥0.90 contradiction-recall** (point estimate), reported alongside
a Wilson score interval so the gold-set size, and the uncertainty it implies, stays visible rather than
hidden. The metric functions
(:func:`accuracy`, :func:`contradiction_recall`, :func:`wilson_interval`) are pure and unit-tested with
exact assertions; :func:`evaluate` is the thin driver that runs an injected
:class:`~palimpsest.ports.Classifier` over the gold and assembles the report. The actual model run is a
``weights``-marked test, skipped wherever ``torch`` is absent (i.e. CI).
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from palimpsest.ports import Classifier, NliLabel

DEFAULT_GOLD_PATH = Path(__file__).parent / "nli_gold.jsonl"


@dataclass(slots=True)
class GoldExample:
    premise: str
    hypothesis: str
    label: NliLabel


def load_gold(path: str | Path = DEFAULT_GOLD_PATH) -> list[GoldExample]:
    """Parse the JSONL gold set into typed examples."""
    out: list[GoldExample] = []
    for raw in Path(path).read_text("utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        out.append(GoldExample(row["premise"], row["hypothesis"], NliLabel(row["label"])))
    return out


def wilson_interval(successes: int, n: int, *, z: float = 1.96) -> tuple[float, float]:
    """The Wilson score confidence interval for a binomial proportion. Returns ``(low, high)`` clamped
    to ``[0, 1]``; an empty sample is the vacuous ``(0.0, 1.0)``. Pure — no model, no randomness."""
    if n <= 0:
        return (0.0, 1.0)
    if not 0 <= successes <= n:
        raise ValueError(f"successes {successes} out of range for n={n}")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _as_label(value: NliLabel | str) -> NliLabel:
    return value if isinstance(value, NliLabel) else NliLabel(value)


def accuracy(predicted: Sequence[NliLabel | str], gold: Sequence[NliLabel | str]) -> float:
    """Fraction of exactly-correct predictions."""
    if len(predicted) != len(gold):
        raise ValueError("predicted and gold must be the same length")
    if not gold:
        return 0.0
    hits = sum(_as_label(p) == _as_label(g) for p, g in zip(predicted, gold, strict=True))
    return hits / len(gold)


def contradiction_recall(predicted: Sequence[NliLabel | str], gold: Sequence[NliLabel | str]) -> float:
    """Recall on the CONTRADICTION class — of the gold contradictions, the fraction the head catches.
    This is the metric that matters most: a missed contradiction is a silently stale belief."""
    if len(predicted) != len(gold):
        raise ValueError("predicted and gold must be the same length")
    relevant = [(p, g) for p, g in zip(predicted, gold, strict=True) if _as_label(g) is NliLabel.CONTRADICTION]
    if not relevant:
        return 0.0
    caught = sum(_as_label(p) is NliLabel.CONTRADICTION for p, _ in relevant)
    return caught / len(relevant)


def cohens_kappa(a: Sequence[NliLabel | str], b: Sequence[NliLabel | str]) -> float:
    """Cohen's κ between two raters' label sequences — chance-corrected agreement. This is the metric
    for the local-judge ↔ GPT-4o **calibration note**: it answers "do the two judges agree *beyond
    chance*?", which raw accuracy cannot. Pure; the judge runs that feed it are gated elsewhere.
    Returns 1.0 on perfect agreement, 0.0 at chance, negative below chance."""
    if len(a) != len(b):
        raise ValueError("rater sequences must be the same length")
    n = len(a)
    if n == 0:
        return 0.0
    la = [_as_label(x) for x in a]
    lb = [_as_label(x) for x in b]
    observed = sum(x == y for x, y in zip(la, lb, strict=True)) / n
    labels = set(la) | set(lb)
    expected = sum((la.count(label) / n) * (lb.count(label) / n) for label in labels)
    if expected >= 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def evaluate(classifier: Classifier, gold: Sequence[GoldExample], *, z: float = 1.96) -> dict[str, float]:
    """Run ``classifier`` over ``gold`` and report accuracy / contradiction-recall with Wilson bounds."""
    predicted = [classifier.classify(ex.premise, ex.hypothesis).label for ex in gold]
    truth = [ex.label for ex in gold]
    n_contra = sum(g is NliLabel.CONTRADICTION for g in truth)
    n_acc_hits = sum(_as_label(p) == g for p, g in zip(predicted, truth, strict=True))
    n_contra_hits = sum(
        _as_label(p) is NliLabel.CONTRADICTION
        for p, g in zip(predicted, truth, strict=True)
        if g is NliLabel.CONTRADICTION
    )
    acc_lo, acc_hi = wilson_interval(n_acc_hits, len(truth), z=z)
    rec_lo, rec_hi = wilson_interval(n_contra_hits, n_contra, z=z)
    return {
        "n": float(len(truth)),
        "accuracy": accuracy(predicted, truth),
        "accuracy_wilson_low": acc_lo,
        "accuracy_wilson_high": acc_hi,
        "contradiction_recall": contradiction_recall(predicted, truth),
        "contradiction_recall_wilson_low": rec_lo,
        "contradiction_recall_wilson_high": rec_hi,
    }


__all__ = [
    "GoldExample",
    "DEFAULT_GOLD_PATH",
    "load_gold",
    "wilson_interval",
    "accuracy",
    "contradiction_recall",
    "cohens_kappa",
    "evaluate",
]
