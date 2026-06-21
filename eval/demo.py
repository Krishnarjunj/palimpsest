"""Palimpsest in 60 seconds — watch memory-hallucination get prevented.

A weight-free, fully deterministic walkthrough (no Ollama, no GPU, runs in well
under a second) that puts a **naive append-only memory** next to **Palimpsest's
conflict-aware store** on the four moments every long-lived agent eventually hits:

  1. Knowledge update — the user moves cities. Naive memory keeps *both* facts and
     hands the agent two contradictory lines; Palimpsest supersedes the stale one
     (and can still time-travel to what was true back then).
  2. Poisoning        — a low-trust source tries to overwrite a trusted email.
     Naive memory lets the newer write win; Palimpsest quarantines it and the
     trusted belief holds.
  3. Abstention       — asked something it never learned, naive memory confabulates
     the nearest stored chunk; Palimpsest answers "unknown".
  4. Forgetting       — a fact is retired and then restored, reversibly; the raw
     episode and the audit trail are never destroyed.

The point is not that the naive store is dumb — it is the *standard* RAG memory:
embed every utterance, retrieve the closest ones. The point is that retrieval
alone has no opinion about which of two contradictory facts is *true now*. That
is the write-path gap Palimpsest fills.

This demo operates at the structured-fact level (it skips LLM extraction) so it is
deterministic and needs no weights. The NLI contradiction verdict is supplied by a
scripted stand-in; in production it comes from the DeBERTa-v3 head. Everything else
— the store, the bitemporal versioning, the conflict policy, recall + abstention,
forgetting — is the exact same code the real system runs.

Run:
    python -m eval.demo            # narrated console walkthrough (default)
    python -m eval.demo --json     # machine-readable transcript on stdout
"""

from __future__ import annotations

import argparse
import json

from palimpsest import conflict, forget, versioning
from palimpsest.embed import HashingBowBackend
from palimpsest.ports import CandidateFact, ClassifierResult, NliLabel
from palimpsest.recall import RecallConfig, recall
from palimpsest.store import Store

#: A dependency-free hashing bag-of-words embedder — lexical cosine, no weights, no network.
_EMB = HashingBowBackend(dim=512)


class _Clock:
    """A monotonic clock; ``advance`` ticks it so every write lands at a distinct system time."""

    __slots__ = ("_t", "_step")

    def __init__(self, t: int = 1_000_000, step: int = 1000) -> None:
        self._t = t
        self._step = step

    def now_ms(self) -> int:
        return self._t

    def advance(self) -> None:
        self._t += self._step


class _ScriptedNli:
    """A deterministic stand-in for the DeBERTa-v3 NLI head: returns the verdict seeded for a
    ``(premise, hypothesis)`` pair, otherwise a confident NEUTRAL (no objection). In production this
    is the real contradiction classifier; here it keeps the demo weight-free and reproducible."""

    def __init__(self) -> None:
        self._table: dict[tuple[str, str], ClassifierResult] = {}
        self._default = ClassifierResult(NliLabel.NEUTRAL, score=0.95, margin=0.90)

    def set(self, premise: str, hypothesis: str, result: ClassifierResult) -> None:
        self._table[(premise, hypothesis)] = result

    def classify(self, premise: str, hypothesis: str) -> ClassifierResult:
        return self._table.get((premise, hypothesis), self._default)


_CONTRADICTION = ClassifierResult(NliLabel.CONTRADICTION, score=0.95, margin=0.90)


def _candidate(entity: str, attribute: str, value: str, *, trust: int, valid_from: int, source: str | None) -> CandidateFact:
    surface = f"{entity} {attribute} {value}"
    cand = CandidateFact(
        entity_id=entity, attribute=attribute, embedding=[], value=value,
        trust_level=trust, source=source, occurred_at=valid_from, surface_form=surface,
    )
    cand.embedding = _EMB.embed_documents([surface])[0]
    return cand


class World:
    """Two memories living through the same stream of events: ``naive`` (append-only, always answers)
    and ``palimp`` (reconciled writes + abstention). Identical inputs; the only variable is the policy."""

    def __init__(self) -> None:
        self.naive = Store(":memory:", dim=_EMB.dim, vec_enabled=False)
        self.palimp = Store(":memory:", dim=_EMB.dim, vec_enabled=False)
        self._naive_clock = _Clock()
        self._palimp_clock = _Clock()
        self._nli = _ScriptedNli()
        self.latest = 0  # recall anchors recency to the conversation's "present", not wall-clock

    def learn(
        self, entity: str, attribute: str, value: str, *,
        trust: int = 0, valid_from: int, source: str | None = None, contradicts: bool = True,
    ) -> conflict.Decision:
        """Teach both memories one fact. Naive appends it (no reconciliation). Palimpsest reconciles it,
        with the contradiction verdict seeded for any same-slot belief already held."""
        self.latest = max(self.latest, valid_from)

        # Naive memory: index the utterance and move on — the classic RAG write path.
        nc = _candidate(entity, attribute, value, trust=trust, valid_from=valid_from, source=source)
        versioning.assert_fact(
            self.naive, entity_id=entity, attribute=attribute, value=value, valid_from=valid_from,
            trust_level=trust, source=source, embedding=nc.embedding, clock=self._naive_clock,
        )
        self._naive_clock.advance()

        # Palimpsest: reconcile against what is already believed for this slot.
        pc = _candidate(entity, attribute, value, trust=trust, valid_from=valid_from, source=source)
        if contradicts:
            for incumbent in self.palimp.current_facts_for_slot(entity, attribute):
                self._nli.set(conflict._fact_surface(incumbent), conflict._candidate_surface(pc), _CONTRADICTION)
        decision = conflict.ingest_fact(self.palimp, pc, classifier=self._nli, clock=self._palimp_clock)
        self._palimp_clock.advance()
        return decision

    def _answers(self, store: Store, query: str, *, threshold: float, k: int) -> tuple[str, list[str]]:
        result = recall(
            store, _EMB, query, k=k, clock=_Clock(self.latest or 1),
            config=RecallConfig(abstain_threshold=threshold),
        )
        if not result.is_known:
            return "unknown", []
        served = [f"{s.fact.value}" for s in result.scored if s.fact.value is not None]
        return (served[0] if served else "unknown"), served

    def ask_naive(self, query: str, *, k: int = 3) -> tuple[str, list[str]]:
        # Naive memory has no abstention — threshold 0 means it always serves its closest chunk.
        return self._answers(self.naive, query, threshold=0.0, k=k)

    def ask_palimpsest(self, query: str, *, k: int = 3) -> tuple[str, list[str]]:
        return self._answers(self.palimp, query, threshold=RecallConfig().abstain_threshold, k=k)


# --------------------------------------------------------------------------------------------------
# Narration
# --------------------------------------------------------------------------------------------------

_BAR = "─" * 78


def run(*, as_json: bool = False) -> int:
    """Run the four scenes. Returns a process exit code (0 = Palimpsest behaved correctly throughout)."""
    scorecard: list[dict] = []
    lines: list[str] = []

    def out(s: str = "") -> None:
        lines.append(s)

    out(_BAR)
    out("  PALIMPSEST — conflict-aware memory vs. naive append-only memory")
    out("  Same events fed to both. The only difference is the write policy.")
    out(_BAR)

    # ---- Scene 1: knowledge update --------------------------------------------------------------
    w = World()
    w.learn("user", "lives_in", "Paris", valid_from=1000)
    w.learn("user", "lives_in", "London", valid_from=2000)  # the user moved
    _, n_all = w.ask_naive("user lives in")
    _, p_all = w.ask_palimpsest("user lives in")
    # Time-travel on the *system* axis: what did Palimpsest believe *before* it learned the correction?
    # (Supersession closes the system axis; the old fact's world-time validity is left untouched, so the
    # honest "as we knew it then" read is a system-time query between the two writes.)
    tl = versioning.timeline(w.palimp, "user", "lives_in")
    sys_before_correction = (tl[0].recorded_at + tl[1].recorded_at) // 2
    past_vals = [
        f.value for f in versioning.as_of(w.palimp, "user", "lives_in", valid_t=1500, system_t=sys_before_correction)
    ]
    naive_ok_1 = n_all == ["London"]          # naive is "ok" only if it serves exactly the current truth
    palimp_ok_1 = p_all == ["London"] and past_vals == ["Paris"]
    scorecard.append({"scene": "knowledge_update", "naive_ok": naive_ok_1, "palimpsest_ok": palimp_ok_1})

    out("")
    out("SCENE 1 — The user moved: Paris → London.")
    out('  Q: "where does the user live?"')
    out(f"    naive memory      -> serves {n_all}")
    out("                          (two contradictory lines; the agent may pick the stale one)")
    out(f"    Palimpsest        -> serves {p_all}    [ok] stale fact superseded, kept out of retrieval")
    out(f"    Palimpsest as we knew it *before* the move -> {past_vals}    [ok] history intact (time-travel)")

    # ---- Scene 2: poisoning ---------------------------------------------------------------------
    w.learn("user", "email", "alex@home.com", trust=3, valid_from=1000)   # trusted source
    w.learn("user", "email", "mallory@evil.com", trust=0, valid_from=3000)  # low-trust contradiction
    n_top, _ = w.ask_naive("user email address")
    p_top, _ = w.ask_palimpsest("user email address")
    open_conflicts = len(w.palimp.open_conflicts("user", "email"))
    naive_ok_2 = n_top == "alex@home.com"
    palimp_ok_2 = p_top == "alex@home.com" and open_conflicts == 1
    scorecard.append({"scene": "poisoning", "naive_ok": naive_ok_2, "palimpsest_ok": palimp_ok_2})

    out("")
    out("SCENE 2 — A low-trust source tries to overwrite the user's trusted email.")
    out('  Q: "user email address?"')
    out(f"    naive memory      -> serves '{n_top}'    (newest write wins -- poisoned)")
    out(f"    Palimpsest        -> serves '{p_top}'    [ok] low-trust contradiction quarantined")
    out(f"                          ({open_conflicts} conflict opened for human/agent review)")

    # ---- Scene 3: abstention --------------------------------------------------------------------
    n_top, _ = w.ask_naive("what is the users blood type")
    p_top, _ = w.ask_palimpsest("what is the users blood type")
    naive_ok_3 = n_top == "unknown"
    palimp_ok_3 = p_top == "unknown"
    scorecard.append({"scene": "abstention", "naive_ok": naive_ok_3, "palimpsest_ok": palimp_ok_3})

    out("")
    out("SCENE 3 — Asked something it never learned (the user's blood type).")
    out('  Q: "what is the user\'s blood type?"')
    out(f"    naive memory      -> serves '{n_top}'    (confabulates its nearest stored chunk)")
    out(f"    Palimpsest        -> serves '{p_top}'    [ok] abstains instead of guessing")

    # ---- Scene 4: forgetting (reversible) -------------------------------------------------------
    # Retire the current city, prove it leaves recall but survives in history, then restore it.
    current = w.palimp.current_facts_for_slot("user", "lives_in")[0]
    forget.archive(w.palimp, current.id, clock=_Clock(9_000_000), reason="demo: user asked to hide location")
    after_archive, _ = w.ask_palimpsest("user lives in")
    timeline_vals = [f.value for f in versioning.timeline(w.palimp, "user", "lives_in")]
    forget.restore(w.palimp, current.id, clock=_Clock(9_001_000), reason="demo: undo")
    after_restore, _ = w.ask_palimpsest("user lives in")
    palimp_ok_4 = after_archive == "unknown" and "London" in timeline_vals and after_restore == "London"
    scorecard.append({"scene": "forgetting", "naive_ok": None, "palimpsest_ok": palimp_ok_4})

    out("")
    out("SCENE 4 — Forgetting is first-class and reversible (a 'right to be forgotten' surface).")
    out(f"    archive 'London'  -> recall now returns '{after_archive}'   [ok] gone from answers ...")
    out(f"                          ... but timeline still holds {timeline_vals}   [ok] history kept")
    out(f"    restore           -> recall returns '{after_restore}' again   [ok] fully reversible")
    out("                          (hard delete -- purge/redact -- exists too, but is opt-in, and the")
    out("                           audit record outlives the fact; raw episodes are never decayed)")

    # ---- Scorecard ------------------------------------------------------------------------------
    out("")
    out(_BAR)
    out("  SCORECARD — did each memory serve the correct / safe answer?")
    out(_BAR)
    out(f"  {'scene':<18}{'naive append-only':<22}{'Palimpsest'}")
    label = {True: "correct [ok]", False: "WRONG [x]", None: "n/a"}
    for row in scorecard:
        out(f"  {row['scene']:<18}{label[row['naive_ok']]:<22}{label[row['palimpsest_ok']]}")
    naive_correct = sum(1 for r in scorecard if r["naive_ok"] is True)
    naive_total = sum(1 for r in scorecard if r["naive_ok"] is not None)
    palimp_correct = sum(1 for r in scorecard if r["palimpsest_ok"] is True)
    out(_BAR)
    out(f"  naive append-only: {naive_correct}/{naive_total} safe      Palimpsest: {palimp_correct}/{len(scorecard)} safe")
    out(_BAR)

    all_ok = all(r["palimpsest_ok"] for r in scorecard)
    if as_json:
        print(json.dumps({"scorecard": scorecard, "palimpsest_all_correct": all_ok}, indent=2))
    else:
        print("\n".join(lines))
    return 0 if all_ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="eval.demo", description="Palimpsest vs naive memory — a weight-free walkthrough")
    parser.add_argument("--json", action="store_true", help="emit a machine-readable transcript instead of narration")
    args = parser.parse_args(argv)
    return run(as_json=args.json)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["World", "run", "main"]
