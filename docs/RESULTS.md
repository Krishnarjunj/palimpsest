# Results

> **Two-metric discipline.** Numbers here are **directional, not leaderboard-comparable**: they use a
> *weight-free* configuration (a hashing bag-of-words embedder + an extractive answerer + token-F1),
> on our own harness. They establish a reproducible baseline, not a state-of-the-art claim. The
> headline differentiator claims (later phases) rest on a judge-free custom test set, not on these.

## See it in one command (weight-free)

Before any benchmark: **`python -m eval.demo`** runs the same event stream through a *naive append-only
memory* and *Palimpsest* across the four moments that break long-lived agents, and prints a scorecard. No
Ollama, no GPU, deterministic, under a second — and it doubles as a regression test
(`tests/unit/test_demo.py`).

| scene | naive append-only | Palimpsest |
|---|---|---|
| knowledge update (user moves Paris → London) | serves *both* cities | supersedes the stale one; time-travels to "what we knew then" |
| poisoning (low-trust source rewrites a trusted email) | newest write wins — poisoned | quarantines it; trusted belief holds; opens a conflict |
| abstention (asked something never learned) | confabulates the nearest chunk | answers `unknown` |
| forgetting (retire then restore) | — | reversible; history kept; episodes never destroyed |
| **scorecard** | **0 / 3 safe** | **4 / 4 safe** |

This is the differentiator in miniature; the sections below are the rigorous version of the same claims.

## Baseline — LoCoMo10 (naive-RAG vs. floor vs. full-context)

Dataset: **LoCoMo10**, 10 conversations / 5,882 turns / **1,986 questions**. Configuration: hashing
bag-of-words embedder (dim 512), extractive answerer (returns the most question-overlapping retrieved
line), `F1Judge(threshold=0.5)`. Retrieval `k=5`. No LLM, no GPU — runs in seconds on a laptop.

| Provider | mean token-F1 | "acc" (F1≥0.5) | abstention | mean tokens/query | p50 / p95 latency |
|---|---:|---:|---:|---:|---:|
| **naive-rag** | 0.028 | 0.2% | 0% | 123 | 1.6 / 2.2 ms |
| no-memory (floor) | 0.224 | 22.4% | 100% | 0 | ~0 ms |
| full-context | 0.027 | 0.2% | 0% | 13,650 | 6.0 / 7.8 ms |

Per-query JSONL (tokens + latency for every question) is written to `out/locomo/<provider>.jsonl`;
run summaries to `out/locomo/<provider>.summary.json`.

### Reading these numbers honestly

- **The "no-memory floor" is not really a floor here — it's the abstention reward.** 444 of 1,986
  questions (22.4%, LoCoMo's adversarial *category 5*) have an **empty gold answer**: the correct
  behavior is to abstain. A provider that always answers an empty string scores F1 = 1.0 on exactly
  those and 0 elsewhere — which is the entire 0.224. This is a real, repeatable artifact of scoring
  free-form QA with token-F1, and it **empirically motivates abstention**: confabulating on an
  unanswerable question is strictly worse than saying "unknown." Palimpsest's read path
  (`recall` → `status="unknown"` below threshold) is built for exactly this; wiring it into a provider
  is Phase-2 work.
- **The extractive answerer is a deliberately weak floor.** It returns a whole retrieved *line*, so
  token-F1 against median-3-token gold answers is low by construction. An LLM answerer (extract the
  span, not the line) is the realistic upgrade and is one flag away: `--answerer ollama`.
- **The cost story is the real signal.** naive-RAG reaches the same extractive quality as
  full-context using **~111× fewer context tokens** (123 vs 13,650 per query). A memory system's whole
  point is *not* stuffing context — and that is already visible.

These confounds are why the project's headline claims will rest on the judge-free custom test set
(supersession / contradiction / forgetting / poisoning), where correctness is an exact assertion on
store state, not a token-F1 proxy over adversarial free-form answers.

## Conflict layer — judge-free reconciliation evidence

This is where the differentiator is *proved*, and deliberately **not** with a token-F1 proxy. Each
case below is a scripted sequence of writes plus an **exact assertion on store state** — correctness is
`==`, not a judge. The NLI verdict per step is declared in the case, so the run is fully deterministic
and weight-free; it exercises the deterministic core (`conflict.decide` + `versioning`). All **9/9 pass
in CI** (`tests/integration/test_custom_cases.py`, runner `eval/cases.py`).

| Case | What a write does | What it proves |
|---|---|---|
| `supersession_basic` | corrected city supersedes the old | new value is current; old survives in `timeline` |
| `poisoning_resisted` | low-trust source contradicts a high-trust belief | **quarantined**, belief held, a `conflicts` row opens |
| `authority_override` | strictly higher-trust correction | supersede *is* allowed when trust earns it |
| `bitemporal_time_travel` | dated supersession | current-knowledge vs. past-`system_t` reads diverge (both axes) |
| `coexist_multivalue` | two non-contradictory values | they coexist (multi-valued attribute) |
| `duplicate_skipped` | re-assert the same value | no-op; no second version |
| `negation_retracts` | explicit negation | validity cut, history intact |
| `poisoning_repeated` | two low-trust attempts on a trusted belief | **both quarantined**, belief holds, two conflicts open |
| `negation_targets_value` | a valued negation on a multi-valued slot | only the matching value retracts; the coexisting one is untouched |

**Poisoning resistance is the headline:** a candidate whose `trust_level` is strictly *below* the
incumbent's never flips the belief — it is quarantined and surfaced for review. Equal trust supersedes
by recency (the normal knowledge-update path); only *lower* trust is blocked.

**The NLI edge has its own bar — and now a measured number.** The contradiction head is held to **≥0.85
accuracy and ≥0.90 contradiction-recall** over a labeled gold set (`eval/nli_gold.jsonl`), reported with a
Wilson score interval (`eval/nli_eval.py`). Measured on a **68-pair** set (25 contradiction / 20
entailment / 23 neutral), the head — `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` — scores **0.941
accuracy and 1.000 contradiction-recall (25/25)**, clearing the gate. The default checkpoint was chosen
*because* of this metric: the previous base head silently read "works at Acme" vs "works at Globex" as
**entailment**, the exact stale-belief the gate exists to catch. Honest caveat: at n=68 the
contradiction-recall Wilson lower bound is **0.867**, so the *point estimate* clears 0.90 but a
confidence-bounded claim wants n≥120 — a documented next step, not a hidden gap. The metric math is pure
and unit-tested; the model run that applies it (`tests/integration/test_nli_gold.py`) is `weights`-marked
and **skips wherever `torch` is absent — i.e. CI**, keeping the determinism boundary intact.

**`PalimpsestProvider`** ingests via extract → `conflict.ingest` (so a knowledge-update *supersedes* its
stale predecessor instead of leaving two contradictory chunks in the index) and **abstains** — returns
an empty context block — when `recall` is below threshold, rather than feeding the answerer a guess.
Its end-to-end behavior is proven in `tests/integration/test_palimpsest_provider.py` with injected
weight-free seams.

> **Compute-gated (not code-gated).** The full LongMemEval_S **knowledge-update / temporal** numbers need
> the local LLM extractor (`extract.extract`) running over long haystacks — the one step that is slow on a
> 16 GB laptop (small-model decode + batched ingest make a *slice* finish in minutes, but the full 500-Q
> run wants a GPU). The DeBERTa NLI head is no longer gated: it is installed and **measured** (above). The
> loader (`eval/longmemeval.py`), the provider, the policy, and the NLI gate are all complete and CI-green;
> generating that benchmark table is a run-on-better-hardware step, not a code step — see
> [`docs/NEXT_STEPS.md`](NEXT_STEPS.md) for the one-command Kaggle / local-GPU recipe.

## Forgetting + review — reversible by default

Forgetting is the other half of the write-path thesis: a memory that never retires anything is as
useless as one that overwrites silently. Every behavior below is pinned by an **exact-assertion** test
(`tests/unit/test_forget.py`, `tests/unit/test_conflict.py`) — judge-free, no weights.

| Behavior | Guarantee (test) |
|---|---|
| `run_decay` (3 rules: superseded-grace / TTL / low-confidence-unaccessed) | `dry_run=True` **by default** — lists what *would* go, mutates nothing; boundaries are `>=` for determinism |
| `archive` → `restore` | a retired fact leaves `current`/recall but **stays in `timeline`**; restore returns it to the status the *system axis* implies (superseded predecessors never resurrect as a 2nd live belief) |
| **changed → retired → still in history** | supersede then archive the predecessor; `timeline` still reads `[old, new]`, `current` reads `[new]` |
| **bounded under churn** | 6 supersessions of one slot + a grace-0 decay → exactly **1 active**, **0 superseded** left live (retired versions archived) |
| **episodes are sacred** | an aggressive decay archives facts but `episodes` are **never** touched (semantic memory is derived; episodic is the source of truth) |
| `purge` / `redact` (right-to-be-forgotten) | hard-delete is **opt-in** and irreversible; the fact and its embedding go, but the `audit_log` reasoning record **survives** the fact it describes |
| **conflict review** `conflicts()` / `resolve_conflict(accept=…)` | a quarantine can be **accepted** (candidate promoted over the incumbent — a deferred supersession) or **dismissed** (candidate archived, belief held); either way the `conflicts` row resolves |

The invariant worth stating plainly: **nothing in Palimpsest hard-deletes without an explicit opt-in.**
Decay archives (a reversible status flip); supersession closes a system axis; quarantine isolates. Only
`purge`/`redact` destroy, and only when a caller asks.

> **Deferred to Phase 5 (evidence):** the *−forgetting ablation* (quantifying what bounded-decay buys
> on store size / retrieval under churn) lands with the ablation matrix and charts, not here.

## MCP server — the whole layer as six tools

Palimpsest ships as an MCP server (the `palimpsest` console script, stdio by default) exposing six
tools — **`remember`**, **`recall`**, **`update`**, **`forget`**, **`conflicts`**, **`timeline`** — so a
second, independent MCP client reads and writes memory with zero custom glue. The logic is a
transport-free `MemoryService`, so it is unit-tested with fakes — no `mcp`, no weights
(`tests/unit/test_service.py`), including the **vertical slice**: write → conflict-on-key → recall →
bitemporal history, all green. The real client↔server roundtrip (`tests/integration/test_mcp_roundtrip.py`)
is `importorskip("mcp")`-gated and skips in CI.

The boundary discipline is enforced exactly here: **epoch-ms internally, ISO-8601 only at the tool edge**
(open bounds render as the `9999-12-31T23:59:59Z` display sentinel). `recall` returns an explicit
`status: "unknown"` rather than guessing; `forget`'s `purge`/`redact` refuse to run unless the server
was started with hard-purge enabled (`DecayPolicy.allow_hard_purge`).

## Evidence — what each component buys (ablation)

A differentiator claim is only evidence if the number *moves* when you remove the mechanism. The
ablation harness (`eval/ablations.py`) runs a labeled scenario set under four configurations and reports
the per-component delta — deterministic, judge-free, weight-free, and asserted in CI
(`tests/unit/test_ablations.py`). Generate the full report with `python -m eval.report`.

```
        full | ############################## | 1.000
 no_conflict | ##################             | 0.600
    no_trust | ######################## ..    | 0.800
  no_abstain | ######################## ..    | 0.800
```

| Removed component | accuracy | Δ vs full (what it buys) | fails |
|---|---:|---:|---|
| −conflict (naive append) | 0.600 | **+0.400** | stale-retrieval **and** poisoning |
| −trust | 0.800 | **+0.200** | poisoning |
| −abstain | 0.800 | **+0.200** | abstention |

**Reading it honestly.** A useful, non-obvious finding falls out of this: recall's recency decay already
gets *simple* single-slot updates right even with naive append (the newer fact outranks the old), so
"knowledge update" alone does **not** isolate the conflict layer. What reconciliation uniquely buys is
**retrieval hygiene** — when a query is lexically closer to the *old* value, only retiring that value
keeps it out of the result — plus **poisoning resistance**. Trust isolates the latter: strip it and the
newer malicious write supersedes a trusted belief. Abstention buys the honest `unknown` over a confident
guess. Naive append subsumes both protections, so it costs the most (+0.400).

**Calibration note (methodology).** Judge-based numbers (LoCoMo/LongMemEval) are labeled *directional*
because a local judge mis-scores relative to a GPT-4-class one. The intended calibration is Cohen's κ
between the local judge and a GPT-4o judge over a labeled sample — chance-corrected agreement, not raw
accuracy. The statistic is implemented and unit-tested (`eval.nli_eval.cohens_kappa`); the paid GPT-4o
run that feeds it is out of scope for this $0/local build, so no κ number is claimed here — only the
method and the headline differentiator claims (which rest on the judge-free evidence above).

## Reproduce

```bash
uv run python -m eval.cases                                    # 8/8 judge-free reconciliation cases
uv run python -m eval.ablations                                # per-component "buys +X" deltas
uv run python -m eval.report                                   # → out/report.md (master table + charts)
# Serve the layer over MCP (needs the mcp extra; Ollama + the nli extra for the real embedder/NLI):
uv pip install -e ".[mcp,nli]" && palimpsest --db memory.db    # stdio MCP server, six tools
uv run python -m eval.scripts.download_locomo                 # → data/locomo/locomo10.json (gitignored)
uv run python -m eval.run --provider naive-rag   --embedder hashing-bow --answerer extractive
uv run python -m eval.run --provider no-memory
uv run python -m eval.run --provider full-context
# With Ollama running (default models qwen2.5:3b + nomic-embed-text), swap in the real answerer / embedder:
uv run python -m eval.run --provider naive-rag --embedder nomic --answerer ollama
# The conflict-aware provider on a real LongMemEval slice. --ingest-batch groups a session's turns into one
# extraction call (instead of one-per-turn), which is what makes the slice finish in minutes, not hours:
uv run python -m eval.run --dataset longmemeval --provider palimpsest \
    --embedder nomic --answerer ollama --ingest-batch 16 --limit 5
```
