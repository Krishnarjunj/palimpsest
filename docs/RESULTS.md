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

## Reproduce

```bash
uv run python -m eval.scripts.download_locomo                 # → data/locomo/locomo10.json (gitignored)
uv run python -m eval.run --provider naive-rag   --embedder hashing-bow --answerer extractive
uv run python -m eval.run --provider no-memory
uv run python -m eval.run --provider full-context
# With Ollama running (qwen3:8b), swap in the real answerer / embedder:
uv run python -m eval.run --provider naive-rag --embedder nomic --answerer ollama
```
