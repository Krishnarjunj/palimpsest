# Results

> **Two-metric discipline.** Numbers here are **directional, not leaderboard-comparable**: they use a
> *weight-free* configuration (a hashing bag-of-words embedder + an extractive answerer + token-F1),
> on our own harness. They establish a reproducible baseline, not a state-of-the-art claim. The
> headline differentiator claims (later phases) rest on a judge-free custom test set, not on these.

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
and weight-free; it exercises the deterministic core (`conflict.decide` + `versioning`). All **7/7 pass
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

**Poisoning resistance is the headline:** a candidate whose `trust_level` is strictly *below* the
incumbent's never flips the belief — it is quarantined and surfaced for review. Equal trust supersedes
by recency (the normal knowledge-update path); only *lower* trust is blocked.

**The NLI edge has its own bar.** The contradiction head is held to **≥0.85 accuracy and ≥0.90
contradiction-recall** over a labeled 21-pair gold set (`eval/nli_gold.jsonl`), reported with a Wilson
score interval (`eval/nli_eval.py`). The metric math is pure and unit-tested; the model run that
applies it (`tests/integration/test_nli_gold.py`) is `weights`-marked and **skips wherever `torch` is
absent — i.e. CI**, keeping the determinism boundary intact.

**`PalimpsestProvider`** ingests via extract → `conflict.ingest` (so a knowledge-update *supersedes* its
stale predecessor instead of leaving two contradictory chunks in the index) and **abstains** — returns
an empty context block — when `recall` is below threshold, rather than feeding the answerer a guess.
Its end-to-end behavior is proven in `tests/integration/test_palimpsest_provider.py` with injected
weight-free seams.

> **Ollama-gated.** The full LongMemEval_S **knowledge-update / temporal** numbers need the local LLM
> extractor (`extract.extract`) and the DeBERTa NLI weights, neither installed in this environment. The
> loader (`eval/longmemeval.py`), the provider, the policy, and the NLI gate are all complete and
> CI-green; generating that benchmark table is a run-with-Ollama step, not a code step.

## Reproduce

```bash
uv run python -m eval.cases                                    # 7/7 judge-free reconciliation cases
uv run python -m eval.scripts.download_locomo                 # → data/locomo/locomo10.json (gitignored)
uv run python -m eval.run --provider naive-rag   --embedder hashing-bow --answerer extractive
uv run python -m eval.run --provider no-memory
uv run python -m eval.run --provider full-context
# With Ollama running (qwen3:8b), swap in the real answerer / embedder:
uv run python -m eval.run --provider naive-rag --embedder nomic --answerer ollama
```
