# Next steps — where Palimpsest stands and what to run next

*Handoff written 2026-06-22. Read this first.*

---

## TL;DR (the 60-second version)

- **The project is portfolio-ready as a systems + evaluation project right now.** The differentiator
  (the conflict-aware *write* path) is **proven with judge-free, exact-assertion evidence** — 9/9
  reconciliation cases, a component ablation (reconciliation +0.400, trust +0.200, abstention +0.200),
  and a one-command live demo (`python -m eval.demo`, naive 0/3 vs Palimpsest 4/4). The NLI head is now
  **measured** (0.941 accuracy / 1.000 contradiction-recall on 68 pairs). 214 tests green, ruff clean.
- **The one thing not yet measured is the LongMemEval *benchmark headline number*.** That is **not a code
  gap** — every piece (loader, provider, policy, batched ingest, NLI gate) is built and green. It is a
  **compute** gap: LLM extraction over ~115K-token / ~490-turn haystacks is slow on a 16 GB MacBook Air
  (CPU decode ≈ 5.5 tok/s).
- **Recommendation:** do **not** keep grinding the full benchmark on this Mac. Use it for code + the
  weight-free evidence (done). Move the *benchmark run* to a GPU. Best free option, in order:
  1. **Kaggle free tier (T4, 30 GPU-h/week)** — best for the full 500-question run. Recipe below.
  2. **Your 3050 laptop** — great for iterating on slices (10–50 Q) and threshold tuning.
  3. **Lightning.ai free credits** — equivalent to Kaggle; use if you prefer its UX.
- **Before the full run, there is one honest open problem to fix** (see §4): the first real slices
  **abstained** (F1 = 0). The store now fills (open-vocab extraction landed), so the remaining work is
  **retrieval/abstention tuning + a real LLM answerer**, not plumbing.

---

## 1. What was done in this overnight session

- **`eval/demo.py`** — a weight-free, sub-second, side-by-side walkthrough (naive append-only vs
  Palimpsest) across knowledge-update, poisoning, abstention, forgetting. Prints a scorecard; `--json`
  for machines; doubles as a regression test. **This is the single best thing to show a reviewer.**
- **NLI head measured + improved.** Diagnosed that the old base head read "works at Acme" vs "works at
  Globex" as *entailment*; swapped the default to `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` and
  expanded the gold set to 68 fair pairs. Gate now passes (with an honest Wilson-interval caveat).
- **Correctness hardening from a code audit:** removed an N+1 query in `store.search` (one batched
  lookup), made `RecallConfig.k` live + tunable through `MemoryService`, made `forget.purge` refuse a
  missing fact (audit-log integrity), and fixed valued-negation targeting on multi-valued slots. New
  tests for each; corrected doc/code mismatches (the "CTE/JOIN" description, the repo-layout block).
- **Docs:** `docs/research/landscape-2026.md` (competitive positioning), this file, and refreshed
  README/RESULTS.
- **Everything is committed** on branch **`feat/eval-evidence-and-report`** (not pushed; main untouched).
  See §6.

---

## 2. Hardware decision — should you move off the Mac?

| Task | This MacBook Air (16 GB, CPU) | 3050 laptop (4 GB VRAM) | Kaggle T4 (free) |
|---|---|---|---|
| Run the test suite + weight-free evidence (`demo`, `cases`, `ablations`) | ✅ instant | ✅ | ✅ (overkill) |
| NLI gold-set measurement (CPU, 68 pairs) | ✅ ~20 s | ✅ | ✅ |
| LongMemEval **slice** (5–50 Q) for tuning | ⚠️ minutes–hours | ✅ good | ✅ good |
| LongMemEval **full 500-Q headline** | ❌ impractical | ⚠️ overnight | ✅ **best** |

**Verdict:** keep coding on the Mac; run the **slice-tuning loop on the 3050**; run the **final full
benchmark on Kaggle**. You do not need to buy or rent anything — the free tiers cover it.

Why the Mac struggles: the bottleneck is LLM *extraction* (qwen2.5:3b) over long haystacks. Batched
ingest already collapses a session into one extraction call, which makes a *slice* finish in minutes; but
500 questions × multi-session haystacks is still tens of thousands of generated tokens at ~5.5 tok/s on
CPU. A T4 does ~10–20× that.

---

## 3. Exact commands

### 3a. On the 3050 laptop (or any local box with Ollama)

```bash
# one-time: install Ollama (https://ollama.com/download), then:
git clone <your-repo>  &&  cd palimpsest
uv venv --python 3.11  &&  uv pip install -e ".[dev,eval,nli,mcp]"
./scripts/setup_ollama.sh                 # pulls qwen2.5:3b + nomic-embed-text, health-checks
uv run python -m eval.scripts.download_longmemeval

# a quick slice to confirm the chain answers end-to-end:
uv run python -m eval.run --dataset longmemeval --provider palimpsest \
    --embedder nomic --answerer ollama --ingest-batch 16 --vocab open --limit 10 \
    --out out/lme_slice
```

### 3b. On Kaggle (free T4) — for the full run

1. Push this repo to GitHub (it is currently local-only — see §6).
2. New Kaggle Notebook → Settings → **Accelerator: GPU T4 x2**, **Internet: On**.
3. Paste these cells (also wrapped in `scripts/run_longmemeval.sh`):

```python
# Cell 1 — install Ollama + serve
!curl -fsSL https://ollama.com/install.sh | sh
import subprocess, time
subprocess.Popen(["ollama", "serve"]); time.sleep(5)
!ollama pull qwen2.5:3b
!ollama pull nomic-embed-text
```
```python
# Cell 2 — install Palimpsest
!git clone https://github.com/<you>/palimpsest && cd palimpsest && pip install -e ".[eval,nli,mcp]"
```
```python
# Cell 3 — dataset + run (start with a slice, then scale --limit to 0 for all 500)
!cd palimpsest && python -m eval.scripts.download_longmemeval
!cd palimpsest && python -m eval.run --dataset longmemeval --provider palimpsest \
    --embedder nomic --answerer ollama --ingest-batch 16 --vocab open --limit 50 \
    --out out/lme_kaggle
```

Compare against the baselines on the same harness for the "lift" story:
```bash
python -m eval.run --dataset longmemeval --provider naive-rag --embedder nomic --answerer ollama --limit 50
python -m eval.run --dataset longmemeval --provider full-context --answerer ollama --limit 50
```

---

## 4. The real open problem: why the first slices abstained (F1 = 0)

The first honest end-to-end slices returned `unknown` for most questions. Root causes were diagnosed and
partly fixed; the rest is the tuning loop to run on a GPU box:

1. **Extraction vocabulary (FIXED).** The closed 14-predicate vocab dropped every open-domain fact →
   empty store → 100% abstain. `--vocab open` (now the default) keeps off-vocab predicates. Verify the
   store actually fills: a slice should ingest dozens of facts per session.
2. **Abstention threshold (TUNE).** `DEFAULT_ABSTAIN_THRESHOLD = 0.45` was set for clean personal-attribute
   recall; nomic cosine on open-domain Q→fact pairs may sit lower. Watch `abstention_rate` in the summary;
   if it is high, lower the threshold (try 0.30, 0.25) via a `RecallConfig` and re-measure. The knob is now
   plumbed through `MemoryService` and `recall(config=…)`.
3. **Answerer (UPGRADE).** The extractive answerer returns a whole retrieved line; against short gold
   answers token-F1 is low by construction. Use `--answerer ollama` (LLM reads the retrieved facts and
   extracts the span). This is the realistic configuration for a headline number.
4. **Per-category read.** LongMemEval has distinct question types (knowledge-update, temporal-reasoning,
   single/multi-session, abstention). Palimpsest should shine on **knowledge-update** and **abstention**
   specifically — report per-category, not just the mean, and lead with the categories the write-path
   actually targets. (Add a category breakdown to `eval/metrics.aggregate` if you want this in one pass.)

**Honest framing for the writeup:** lead with the judge-free evidence and the demo (already proven);
present the LongMemEval number as *scale validation in progress*, with the per-category story, not as a
SOTA leaderboard claim (local judges are noisy — see `docs/research/landscape-2026.md`, which notes a
published LoCoMo score that was corrected from 84% to 58% by a competitor).

---

## 5. Stretch (only if the above is solid)

- Larger NLI gold set (n≥120 contradictions) so the Wilson lower bound — not just the point estimate —
  clears 0.90.
- The deferred **−forgetting ablation**: store-size / retrieval-quality under churn.
- BEAM-style scale curve; LongMemEval_M; an optional paid GPT-4o judge anchor (then report Cohen's κ
  between the local and GPT-4o judges — the statistic is already implemented in `eval.nli_eval`).
- A graph-backed variant for multi-hop.

---

## 6. Git / repo state

- All overnight work is on branch **`feat/eval-evidence-and-report`** (local commits, **not pushed**;
  `main` is untouched). Review with `git log main..feat/eval-evidence-and-report`.
- To publish (needed for the Kaggle clone step): create a GitHub repo and
  `git push -u origin feat/eval-evidence-and-report` (or merge to `main` first). Datasets are gitignored
  and are re-downloaded by `eval/scripts/download_*.py`, so nothing large is committed.
- Squash/rename the commits however you like before pushing — they are grouped logically
  (NLI evidence, audit hardening, demo, docs).
