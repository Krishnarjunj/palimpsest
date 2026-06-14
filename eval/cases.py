"""The judge-free custom test set — the differentiator evidence.

LoCoMo/LongMemEval score *retrieval*; they do not score whether a write was *reconciled*. These cases
do, and they do it without a judge: each case is a scripted sequence of writes plus exact expectations
about the resulting belief state (current value, full version history, time-travel reads, quarantine,
open conflicts). The NLI verdict per step is *declared* in the case, so the run is fully deterministic
and weight-free — it exercises the deterministic core (``decide`` + ``versioning``), which is exactly
where the conflict-awareness lives. The model's own accuracy is validated separately in ``nli_eval``.

Run standalone:  ``python -m eval.cases``  (exits non-zero if any case fails).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from palimpsest import conflict, versioning
from palimpsest.conflict import ingest_fact
from palimpsest.embed import HashingBowBackend
from palimpsest.ports import CandidateFact, ClassifierResult, FactStatus, NliLabel
from palimpsest.store import Store

DEFAULT_CASES_DIR = Path(__file__).parent / "cases"


@dataclass(slots=True)
class Case:
    name: str
    description: str
    steps: list[dict]
    expect: dict


@dataclass(slots=True)
class CaseResult:
    name: str
    passed: bool
    failures: list[str] = field(default_factory=list)


class _ScriptedClassifier:
    """A deterministic classifier seeded per step with the case's declared NLI verdict; everything
    unseen is high-margin NEUTRAL (no objection)."""

    def __init__(self) -> None:
        self._table: dict[tuple[str, str], ClassifierResult] = {}
        self._default = ClassifierResult(NliLabel.NEUTRAL, score=0.95, margin=0.90)

    def set(self, premise: str, hypothesis: str, result: ClassifierResult) -> None:
        self._table[(premise, hypothesis)] = result

    def classify(self, premise: str, hypothesis: str) -> ClassifierResult:
        return self._table.get((premise, hypothesis), self._default)


class _StepClock:
    """A clock that advances one fixed tick per write, so every version gets a distinct system time.

    The base/step are round and small (1_000_000, +1000 per write) so a case can name a past *system*
    time directly — e.g. the first write records at system-time 1_000_000, the second at 1_001_000 —
    which is how the bitemporal time-travel cases read a belief "as we knew it then"."""

    def __init__(self, base: int = 1_000_000, step: int = 1000) -> None:
        self._t = base
        self._step = step

    def now_ms(self) -> int:
        return self._t

    def advance(self) -> None:
        self._t += self._step


def load_cases(directory: str | Path = DEFAULT_CASES_DIR) -> list[Case]:
    """Parse every ``*.yaml`` in ``directory`` (sorted by filename for a stable order). A file may hold
    a single case (a mapping) or several (a sequence of mappings)."""
    cases: list[Case] = []
    for path in sorted(Path(directory).glob("*.yaml")):
        doc = yaml.safe_load(path.read_text("utf-8"))
        for entry in doc if isinstance(doc, list) else [doc]:
            cases.append(
                Case(
                    name=str(entry.get("name", path.stem)),
                    description=str(entry.get("description", "")),
                    steps=list(entry.get("steps", [])),
                    expect=dict(entry.get("expect", {})),
                )
            )
    return cases


def _step_to_candidate(step: dict, embedder: HashingBowBackend) -> CandidateFact:
    candidate = CandidateFact(
        entity_id=step["entity"],
        attribute=step["attribute"],
        embedding=[],
        value=step.get("value"),
        value_num=step.get("value_num"),
        trust_level=int(step.get("trust", 0)),
        polarity=step.get("polarity", "affirm"),
        confidence=step.get("confidence"),
        occurred_at=step.get("valid_from"),
        source=step.get("source"),
    )
    candidate.embedding = embedder.embed_documents([conflict._candidate_surface(candidate)])[0]
    return candidate


def _step_nli(step: dict) -> ClassifierResult | None:
    label = step.get("nli")
    if not label:
        return None
    return ClassifierResult(
        NliLabel(label), score=float(step.get("nli_score", 0.95)), margin=float(step.get("nli_margin", 0.90))
    )


def _values(facts) -> list[str]:
    return sorted(f.value for f in facts if f.value is not None)


def _check(store: Store, case: Case, actions: list[str]) -> list[str]:
    failures: list[str] = []
    exp = case.expect

    if "actions" in exp and actions != list(exp["actions"]):
        failures.append(f"actions {actions} != expected {exp['actions']}")

    for c in exp.get("current", []):
        got = _values(versioning.current(store, c["entity"], c["attribute"]))
        want = sorted(c["values"])
        if got != want:
            failures.append(f"current {c['entity']}.{c['attribute']}: {got} != {want}")

    for a in exp.get("as_of", []):
        got = _values(
            versioning.as_of(store, a["entity"], a["attribute"], valid_t=a["valid_t"], system_t=a.get("system_t"))
        )
        want = sorted(a["values"])
        if got != want:
            failures.append(f"as_of {a['entity']}.{a['attribute']}@{a['valid_t']}: {got} != {want}")

    for t in exp.get("timeline", []):
        got = [f.value for f in versioning.timeline(store, t["entity"], t["attribute"])]
        if got != list(t["values"]):
            failures.append(f"timeline {t['entity']}.{t['attribute']}: {got} != {t['values']}")

    if "open_conflicts" in exp:
        n = len(store.open_conflicts())
        if n != exp["open_conflicts"]:
            failures.append(f"open_conflicts {n} != {exp['open_conflicts']}")

    if "quarantined" in exp:
        got = sorted(f.value for f in store.all_facts() if f.status is FactStatus.QUARANTINED)
        if got != sorted(exp["quarantined"]):
            failures.append(f"quarantined {got} != {exp['quarantined']}")

    return failures


def run_case(case: Case, *, embedder: HashingBowBackend | None = None) -> CaseResult:
    """Replay one case against a fresh in-memory store and check every expectation exactly."""
    embedder = embedder or HashingBowBackend(dim=256)
    store = Store(":memory:", dim=embedder.dim, vec_enabled=False)
    classifier = _ScriptedClassifier()
    clock = _StepClock()
    actions: list[str] = []
    try:
        for step in case.steps:
            candidate = _step_to_candidate(step, embedder)
            verdict = _step_nli(step)
            if verdict is not None:
                for incumbent in store.current_facts_for_slot(candidate.entity_id, candidate.attribute):
                    classifier.set(
                        conflict._fact_surface(incumbent),
                        conflict._candidate_surface(candidate),
                        verdict,
                    )
            decision = ingest_fact(store, candidate, classifier=classifier, clock=clock)
            actions.append(decision.action.value)
            clock.advance()
        failures = _check(store, case, actions)
    finally:
        store.close()
    return CaseResult(case.name, not failures, failures)


def run_all(directory: str | Path = DEFAULT_CASES_DIR) -> list[CaseResult]:
    return [run_case(c) for c in load_cases(directory)]


def main() -> int:  # pragma: no cover - exercised via the test suite; this is the CLI entry
    results = run_all()
    failed = 0
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"[{mark}] {r.name}")
        for f in r.failures:
            print(f"        - {f}")
            failed += 1
    print(f"\n{sum(r.passed for r in results)}/{len(results)} cases passed")
    return 1 if failed else 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    sys.exit(main())


__all__ = ["Case", "CaseResult", "DEFAULT_CASES_DIR", "load_cases", "run_case", "run_all"]
