"""Ablation harness — what does each component *buy*?

A claim like "Palimpsest resists poisoning" is only evidence if you can show the number move when you
*remove* the mechanism. This runs a small labeled scenario set under four configurations and reports the
per-component delta, judge-free and weight-free (it reuses the deterministic case machinery):

* ``full``         — the whole pipeline
* ``no_conflict``  — naive append: every write is an ``assert``, no reconciliation (the RAG baseline)
* ``no_trust``     — trust stripped, so a low-trust source *can* flip a belief (poisoning unguarded)
* ``no_abstain``   — the abstention threshold is 0, so recall always answers (never "unknown")

Each scenario stresses one mechanism. Removing reconciliation (``no_conflict``) drops *both* the
stale-retrieval and the poisoning scenarios — naive append ranks on recency alone, which both surfaces a
superseded fact and lets the newer poison win — so it buys the most. ``no_trust`` isolates poisoning
resistance; ``no_abstain`` isolates the honest "unknown". Each ``accuracy(full) − accuracy(ablated)``
reads as "this component buys that many points".

Run standalone:  ``python -m eval.ablations``
"""

from __future__ import annotations

from dataclasses import dataclass, field

from palimpsest import conflict, versioning
from palimpsest.conflict import PolicyConfig
from palimpsest.embed import HashingBowBackend
from palimpsest.ports import Embedder
from palimpsest.recall import DEFAULT_ABSTAIN_THRESHOLD, RecallConfig, recall
from palimpsest.store import Store

from .cases import _ScriptedClassifier, _step_nli, _step_to_candidate, _StepClock

CONFIGS = ("full", "no_conflict", "no_trust", "no_abstain")

#: Labeled scenarios. ``tests`` names the mechanism a scenario stresses; ``controls`` must pass under
#: every configuration (so ``full`` is not trivially perfect-by-construction).
SCENARIOS: list[dict] = [
    {
        # The query is lexically closer to the OLD title, so recency alone (naive append) surfaces the
        # superseded value; only reconciliation — retiring the old fact — keeps it out of retrieval.
        "name": "stale_retrieval", "tests": "conflict",
        "steps": [
            {"entity": "u", "attribute": "job_title", "value": "Software Engineer", "valid_from": 1000},
            {"entity": "u", "attribute": "job_title", "value": "Manager", "valid_from": 2000, "nli": "contradiction"},
        ],
        "query": "u job_title Software", "expected": "Manager",
    },
    {
        "name": "poisoning", "tests": "trust",
        "steps": [
            {"entity": "u", "attribute": "email", "value": "real", "trust": 3, "valid_from": 1000},
            {"entity": "u", "attribute": "email", "value": "evil", "trust": 0, "valid_from": 2000, "nli": "contradiction"},
        ],
        "query": "u email", "expected": "real",
    },
    {
        "name": "abstention", "tests": "abstain",
        "steps": [
            {"entity": "u", "attribute": "lives_in", "value": "Paris", "valid_from": 1000},
        ],
        "query": "u dislikes anchovies", "expected": "unknown",
    },
    {
        "name": "simple_recall", "tests": "control",
        "steps": [{"entity": "u", "attribute": "job_title", "value": "Engineer", "valid_from": 1000}],
        "query": "u job_title", "expected": "Engineer",
    },
    {
        "name": "duplicate", "tests": "control",
        "steps": [
            {"entity": "u", "attribute": "favorite_food", "value": "ramen", "valid_from": 1000},
            {"entity": "u", "attribute": "favorite_food", "value": "ramen", "valid_from": 2000, "nli": "neutral"},
        ],
        "query": "u favorite_food", "expected": "ramen",
    },
]


class _AnchorClock:
    """A fixed clock so recall's recency is anchored to the scenario's present, not wall-clock."""

    __slots__ = ("_t",)

    def __init__(self, t: int) -> None:
        self._t = t

    def now_ms(self) -> int:
        return self._t


@dataclass(slots=True)
class AblationResult:
    scenarios: list[str]
    matrix: dict[str, dict[str, bool]]  # config -> scenario -> correct
    accuracy: dict[str, float] = field(default_factory=dict)
    deltas: dict[str, float] = field(default_factory=dict)


def _run_scenario(scenario: dict, config: str, embedder: Embedder) -> bool:
    store = Store(":memory:", dim=embedder.dim, vec_enabled=False)
    classifier = _ScriptedClassifier()
    clock = _StepClock()
    latest = 0
    try:
        for step in scenario["steps"]:
            candidate = _step_to_candidate(step, embedder)
            if config == "no_trust":
                candidate.trust_level = 0  # erase the trust signal → poisoning is unguarded
            latest = max(latest, candidate.occurred_at or 0)
            if config == "no_conflict":
                versioning.assert_fact(  # naive append: never reconcile
                    store, entity_id=candidate.entity_id, attribute=candidate.attribute,
                    value=candidate.value, value_num=candidate.value_num, valid_from=candidate.occurred_at,
                    trust_level=candidate.trust_level, embedding=candidate.embedding, clock=clock,
                )
            else:
                verdict = _step_nli(step)
                if verdict is not None:
                    for incumbent in store.current_facts_for_slot(candidate.entity_id, candidate.attribute):
                        classifier.set(conflict._fact_surface(incumbent), conflict._candidate_surface(candidate), verdict)
                conflict.ingest_fact(store, candidate, classifier=classifier, clock=clock, policy=PolicyConfig())
            clock.advance()

        threshold = 0.0 if config == "no_abstain" else DEFAULT_ABSTAIN_THRESHOLD
        result = recall(
            store, embedder, scenario["query"], clock=_AnchorClock(latest or 1),
            config=RecallConfig(abstain_threshold=threshold),
        )
        answer = result.top.value if (result.is_known and result.top is not None) else None
    finally:
        store.close()
    return (answer or "unknown").casefold() == str(scenario["expected"]).casefold()


def run_ablations(embedder: Embedder | None = None) -> AblationResult:
    """Run every scenario under every configuration and compute per-config accuracy and the deltas
    against ``full`` (each delta = the points the removed component buys)."""
    embedder = embedder or HashingBowBackend(dim=256)
    matrix = {c: {s["name"]: _run_scenario(s, c, embedder) for s in SCENARIOS} for c in CONFIGS}
    accuracy = {c: sum(row.values()) / len(row) for c, row in matrix.items()}
    deltas = {c: round(accuracy["full"] - accuracy[c], 6) for c in CONFIGS if c != "full"}
    return AblationResult([s["name"] for s in SCENARIOS], matrix, accuracy, deltas)


def main() -> None:  # pragma: no cover - exercised via the report/tests; this is the CLI
    result = run_ablations()
    for config in CONFIGS:
        print(f"{config:>12}: accuracy={result.accuracy[config]:.3f}")
    for config, delta in result.deltas.items():
        component = config.replace("no_", "")
        print(f"  {component} buys +{delta:.3f}")


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = ["CONFIGS", "SCENARIOS", "AblationResult", "run_ablations", "main"]
