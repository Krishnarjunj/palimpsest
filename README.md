# Palimpsest

> *A palimpsest is a manuscript scraped clean and overwritten — the old text still faintly legible beneath the new. That is exactly what this memory layer does to a fact when the world changes: cross out the old, write the new, but keep the trace.*

**Palimpsest is a conflict-aware, bitemporal memory layer for AI agents.** It treats every write as **reconciliation, not append**: it versions facts over two time axes, detects contradictions against existing beliefs, supersedes (never silently overwrites), and forgets on purpose — all reversible and auditable. It runs on a **100% free / local stack** and exposes the whole thing over **MCP**.

---

> 📄 **New here? Open [`index.html`](index.html) in a browser** — an illustrated, plain-language tour of
> the whole project (what it is, the problem, the four ideas, the architecture, the evidence, and what's
> next). Everything below is the technical companion to it.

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
| Inference (extraction · consolidation · answerer) | **Ollama** + `qwen2.5:3b` default (small, non-reasoning, fast); `qwen3:8b` optional for the LLM judge / max-quality extraction, local |
| Embeddings | **nomic-embed-text** (768-dim) via Ollama; `bge-small-en-v1.5` (384) swappable fallback |
| Vector + relational store | **SQLite + sqlite-vec** — a single file, no server |
| Contradiction classifier | **DeBERTa-v3 NLI** (3-class), local |
| MCP layer | official **`mcp`** SDK (FastMCP), stdio default |
| Benchmarks | **LongMemEval_S** (primary) + **LoCoMo** (baseline) |

The only non-zero input is your own hardware + time + electricity. Tuned for **16 GB RAM**.

---

## Status

✅ **Core build complete (phases 0–5).** Every layer is in and CI-green — **214 tests, ~94% coverage,
ruff clean, no weights or network in CI** — and **no `NotImplementedError` stubs remain**:

- **Store** — SQLite + sqlite-vec with a tested numpy-fallback search that returns identical ordered ids.
- **Bitemporal versioning** — assert / supersede / retract / time-travel `as_of` over two time axes.
- **Read path** — `recall` with composite ranking and **abstention** (`unknown`, never a confabulation).
- **Conflict-resolution write pipeline** — a pure, table-driven policy (supersede / quarantine / merge /
  skip / coexist / retract) with **poisoning resistance** by `trust_level`, a DeBERTa-v3 NLI seam behind a
  gold-set contradiction-recall gate, and a **judge-free custom test set** (9/9 in CI, no weights).
- **Forgetting** — reversible policy decay (dry-run default), `archive`/`restore`, opt-in `purge`/`redact`
  (right-to-be-forgotten, audit trail outlives the fact); *episodes are never decayed*. Plus a conflict
  **review surface** (`conflicts()` / accept-or-dismiss).
- **Ingestion** — schema-constrained LLM **extraction** (`extract`) and idempotent, crash-safe
  episodic→semantic **consolidation** (`consolidate`), both tested weight-free against injected clients.
- **MCP server** — the whole layer as six stdio tools over a transport-free, fakes-testable `MemoryService`.
- **Evidence** — an **ablation harness** that quantifies what each component buys (reconciliation +0.400,
  trust +0.200, abstention +0.200) with a generated report. See [`docs/RESULTS.md`](docs/RESULTS.md).

**Runtime-gated (not a code gap):** every module is implemented and CI-green; the paths that touch a
model — the real `nomic`/`bge` embedders, the DeBERTa NLI head, the LLM extractor — run with injected
fakes in CI and need a live model to run for real. `scripts/setup_ollama.sh` is the one-command bridge
(installs the `nli`/`mcp` extras, pulls the models, health-checks the server); the nomic embedding path
is **verified live** by `tests/integration/test_ollama_e2e.py` (real 768-dim semantic recall, skipped
unless Ollama is up). Run the real benchmark with
`uv run python -m eval.run --dataset longmemeval --provider palimpsest --embedder nomic --answerer ollama --ingest-batch 16`.
Ingest is **batched** (`PalimpsestProvider.ingest_batch`): a session is extracted in one LLM call instead
of one-per-turn, which — with the small default extractor — turns a per-turn run that was ~17 h/question
into a slice that finishes in minutes. The **NLI gold-set bar is now measured**: the DeBERTa-v3 head
(`MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`) clears it at **0.941 accuracy / 1.000
contradiction-recall** over a 68-pair set (run locally with the `nli` extra; honest caveat — at n=68 the
recall Wilson lower bound is 0.867, so a confidence-bounded ≥0.90 claim wants a larger set). What is
still *unmeasured* (not unbuilt) is the LongMemEval knowledge-update/temporal number on a real slice
(compute-bound on this laptop — see [`docs/NEXT_STEPS.md`](docs/NEXT_STEPS.md)). Beyond that, only the
**stretch** items remain (BEAM scale curve, LongMemEval_M, an optional paid GPT-4o judge anchor, a graph
variant).

**See it in one command:** `uv run python -m eval.demo` — a weight-free, sub-second walkthrough that puts
naive append-only memory next to Palimpsest across knowledge-update, poisoning, abstention, and forgetting
(scorecard: naive 0/3, Palimpsest 4/4).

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
#      ollama pull qwen2.5:3b && ollama pull nomic-embed-text   # qwen3:8b optional (judge/max-quality)
#      uv pip install -e ".[mcp,nli,eval]"
```

**Design boundary you can rely on:** the deterministic core (`store`, `versioning`, `recall` ranking, conflict *decision table*, `forget`) is pure over `(inputs, injected Clock, injected Classifier outputs)` and unit-tested with exact assertions. The probabilistic edges (embedding, NLI, extraction, judge) are injected behind protocols and tested via record-replay cassettes / statistically. **Weights never load in CI.**

---

## Repository layout

```
src/palimpsest/   ports.py store.py versioning.py conflict.py forget.py nli.py
                  embed.py extract.py recall.py consolidate.py service.py server.py  llm/
eval/             harness.py metrics.py judge.py baselines.py ablations.py report.py
                  cases.py  nli_eval.py  demo.py  run.py  longmemeval.py  locomo.py
                  cases/  scripts/
tests/            unit/  integration/  fixtures/  fakes.py  conftest.py  _cassette_cache.py
docs/             PLAN.md  ARCHITECTURE.md  DECISIONS.md  RESULTS.md  research/
```

---

## License

[Apache-2.0](LICENSE). Code only — benchmark datasets are **not** committed; download them with `eval/scripts/download_*.py`.
