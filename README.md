# Palimpsest

> *A palimpsest is a manuscript scraped clean and overwritten — the old text still faintly legible beneath the new. That is exactly what this memory layer does to a fact when the world changes: cross out the old, write the new, but keep the trace.*

**Palimpsest is a conflict-aware, bitemporal memory layer for AI agents.** It treats every write as **reconciliation, not append**: it versions facts over two time axes, detects contradictions against existing beliefs, supersedes (never silently overwrites), and forgets on purpose — all reversible and auditable. It runs on a **100% free / local stack** and exposes the whole thing over **MCP**.

---

## The gap this fills

Almost every agent-memory framework (Mem0, Zep, …) is strong on the **read path** — retrieve relevant chunks — and weak on the **write/update path**: decide what to store, reconcile it against what's already known, and retire what's stale. That write-path gap is the source of **memory hallucination** — an agent confidently serving a fact that has already been superseded.

Palimpsest is **not** trying to win a leaderboard against Mem0. It targets four axes those tools under-build:

1. **Bitemporal fact versioning** — every fact knows *when it was true in the world* (valid time) and *when the system learned it* (system time). Time-travel queries (`as_of`) are first-class.
2. **Explicit contradiction detection + a resolution policy** — a dedicated NLI head classifies entail/contradict/neutral; a table-driven policy decides supersede / quarantine / merge / skip. **Never a silent overwrite.**
3. **First-class forgetting** — reversible, policy-driven, auditable decay and archival. Doubles as a "right to be forgotten" surface.
4. **Poisoning resistance** — provenance + `trust_level` on every fact; a single low-trust source cannot flip a high-trust belief (it lands `quarantined` and opens a review row).

What makes this résumé-grade is **the evidence, not the code**: baselines, ablations, and an original judge-free contradiction/poisoning test set that proves what each component buys.

---

## The free stack (every component is $0)

| Layer | Choice |
|---|---|
| Inference (extraction · consolidation · eval judge) | **Ollama** + `qwen3:8b` (Q4), local |
| Embeddings | **nomic-embed-text** (768-dim) via Ollama; `bge-small-en-v1.5` (384) swappable fallback |
| Vector + relational store | **SQLite + sqlite-vec** — a single file, no server |
| Contradiction classifier | **DeBERTa-v3 NLI** (3-class), local |
| MCP layer | official **`mcp`** SDK (FastMCP), stdio default |
| Benchmarks | **LongMemEval_S** (primary) + **LoCoMo** (baseline) |

The only non-zero input is your own hardware + time + electricity. Tuned for **16 GB RAM**.

---

## Status

🚧 **Active build.** Landed so far: the SQLite + sqlite-vec store (with a tested numpy-fallback search
that returns identical ordered ids), bitemporal versioning (assert / supersede / retract / time-travel
`as_of`), the read path (`recall` with composite ranking + abstention), a baseline eval harness with a
reproducible **LoCoMo** number for naive-RAG, and — now — the **conflict-resolution write pipeline**:
a pure, table-driven decision policy (supersede / quarantine / merge / skip / coexist, with poisoning
resistance by `trust_level`), the `ingest` reconciler, a DeBERTa-v3 NLI seam with a gold-set
contradiction-recall gate, a **judge-free custom test set** (supersession / contradiction / bitemporal
time-travel — 7/7 passing in CI with no weights), the LongMemEval_S loader, and a `PalimpsestProvider`
that reconciles writes and abstains instead of confabulating. And — now — the **forgetting subsystem**:
reversible policy-driven decay (dry-run by default), `archive`/`restore` (a retired fact leaves recall
but stays in history), opt-in `purge`/`redact` (right-to-be-forgotten, with the audit trail surviving
the fact), and a conflict **review surface** (`conflicts()` / accept-or-dismiss a quarantine) — with
the *episodes-are-sacred* invariant enforced by test. And — now — the **MCP server**: the whole layer as
six stdio tools (`remember` / `recall` / `update` / `forget` / `conflicts` / `timeline`) over a
transport-free `MemoryService` that is unit-tested with fakes (no `mcp`, no weights), including the
vertical slice write→conflict→recall→history. See [`docs/RESULTS.md`](docs/RESULTS.md).
Next: the evidence layer — poisoning cases, the ablation matrix, and the report charts.

See [`docs/PLAN.md`](docs/PLAN.md) for the phased roadmap and [`docs/DECISIONS.md`](docs/DECISIONS.md)
for locked decisions + pinned versions.

---

## Quickstart (dev)

```bash
# 1. Create the environment (Python 3.11) and install the dev/test deps.
uv venv --python 3.11
uv pip install -e ".[dev]"

# 2. Run the deterministic test suite (replay mode — no model weights, no Ollama needed).
uv run pytest

# 3. (Optional) For the probabilistic edges — extraction, embeddings, NLI, judge —
#    install Ollama, pull the models, and add the heavy extras:
#      ollama pull qwen3:8b && ollama pull nomic-embed-text
#      uv pip install -e ".[mcp,nli,eval]"
```

**Design boundary you can rely on:** the deterministic core (`store`, `versioning`, `recall` ranking, conflict *decision table*, `forget`) is pure over `(inputs, injected Clock, injected Classifier outputs)` and unit-tested with exact assertions. The probabilistic edges (embedding, NLI, extraction, judge) are injected behind protocols and tested via record-replay cassettes / statistically. **Weights never load in CI.**

---

## Repository layout

```
src/palimpsest/   ports.py store.py versioning.py conflict.py forget.py
                  embed.py extract.py recall.py consolidate.py server.py  llm/
eval/             harness.py metrics.py judge.py baselines.py ablations.py report.py
                  longmemeval.py locomo.py  custom/  scripts/
tests/            unit/  integration/  statistical/  cassettes/  fakes.py
docs/             PLAN.md  ARCHITECTURE.md  DECISIONS.md
```

---

## License

[Apache-2.0](LICENSE). Code only — benchmark datasets are **not** committed; download them with `eval/scripts/download_*.py`.
