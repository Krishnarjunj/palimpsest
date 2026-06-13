# Palimpsest — Plan

Conflict-aware, bitemporal memory layer for AI agents, on a 100% free/local stack, exposed over MCP.

> This is the in-repo copy of the implementation plan. The headline phases below are the source of
> truth for what gets built and in what order; each phase is independently demoable.

---

## Why this project

Almost every agent-memory framework (Mem0, Zep, …) is strong on the **read path** (retrieve relevant
chunks) and weak on the **write/update path** (decide what to store, reconcile it against existing
beliefs, retire what's stale). That write-path gap is the source of *memory hallucination* — an agent
confidently serving a fact that has been superseded. Palimpsest treats every write as
**reconciliation, not append**: it versions facts bitemporally, detects contradictions, supersedes
(never silently overwrites), and forgets on purpose — all reversible and auditable.

What makes it résumé-grade is **the evidence, not the code**: baselines, ablations, and an original
judge-free contradiction/poisoning test set that proves what each component buys. Positioning is
explicitly *not* "beat Mem0 on a leaderboard" — it is "a rigorous study of a real failure mode in an
under-served niche (forgetting, poisoning-resistance, bitemporal correctness, zero-infra single-file
MCP-native)."

---

## Phased build (thin vertical slice first; each phase independently demoable)

| Phase | Scope | Done-criteria (measurable) |
|---|---|---|
| **0 Scaffold** | repo tree, `pyproject`, `ci.yml`, `ports.py` contract, `conftest` + both cassette mechanisms, `fakes.py` (FixedClock/StubClassifier/HashEmbedder), download scripts, metrics JSONL schema | `pytest` green locally (replay mode, no weights); a deterministic test does embed→store→retrieve one fact; `store.search` vec0 path == numpy fallback path |
| **1 Vanilla store + baseline** | `versioning` (assert/current/timeline), `recall` ranking+abstention, `NaiveRagProvider`, `harness.answer` seam, `locomo.py` loader + F1/BLEU + judge, metrics logging | a LoCoMo number for naive-RAG on our own harness (labeled *directional*); per-query JSONL with token+latency emitted |
| **2 Conflict layer** | `conflict.decide` table + `ingest`, NLI integration, `supersede`/`as_of` time-travel; custom supersession/contradiction/time_travel cases + runner; NLI gold-set statistical test; `longmemeval.py`; `PalimpsestProvider` | custom cases pass (judge-free); NLI ≥0.85 acc / ≥0.90 contradiction-recall (Wilson CI); Palimpsest beats the baseline on LongMemEval knowledge-update + temporal |
| **3 Forgetting + review** | `forget` decay/archive/restore/purge/redact, `conflicts()` surface; forgetting cases; −forgetting ablation | "fact changed → old retired → still retrievable via history" passes; restore passes; store bounded under churn; episodic-untouched test passes |
| **4 MCP server** | `server.py` six tools, stdio; `test_mcp_roundtrip`, `test_vertical_slice` | a second independent MCP client reads memory with zero custom glue; write→conflict-on-key→recall→MCP green |
| **5 Evidence** | poisoning cases, ablations matrix, report master table + 4 charts, local-judge↔GPT-4o calibration note, README write-up | poisoning cases pass; "component X buys Y points" stated *with a chart*; ablation deltas + cost-quality scatter generated |
| **Stretch** | BEAM scale curve, LongMemEval_M, optional paid GPT-4o anchor, graph variant | scale curve reported (not a point); full-context N/A on _M (a result) |

---

## Determinism boundary

The **deterministic core** (`store`, `versioning`, `conflict.decide`, `forget`, `recall` ranking) is
pure over `(inputs, injected Clock, injected Classifier outputs)` and unit-tested with exact `assert
==`. The **probabilistic edges** (embedding, NLI, extraction, judge) are injected behind protocols
(`ports.py`) and tested via record-replay cassettes / statistically over a labeled gold set. Weights
never load in CI.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the data model and pipelines, and
[`DECISIONS.md`](DECISIONS.md) for locked decisions, pinned versions, and the validated constraints
the design is built around.
