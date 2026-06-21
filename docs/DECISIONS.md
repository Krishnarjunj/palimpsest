# Palimpsest — Decisions & Pinned Versions

A running log of locked decisions, the validated constraints the design is built around, pinned
dependency versions, and open risks. Update this file when a decision changes; do not silently
diverge.

---

## Locked decisions

| Decision | Choice | Consequence |
|---|---|---|
| Target hardware | **16 GB RAM** | Default extraction/consolidation/answerer LLM = `qwen2.5:3b` (small, non-reasoning — fast enough to batch-extract a session per call); `qwen3:8b` optional for the LLM judge / max-quality extraction; nomic embed + DeBERTa NLI fit alongside |
| Embedding default | **nomic-embed-text · 768-dim** (via Ollama) | `vec0` schema = `FLOAT[768] DISTANCE_METRIC=cosine`; `bge-small-en-v1.5`·384 stays a swappable fallback behind one interface |
| Time representation | **integer epoch-ms internally**, ISO-8601 only at MCP/eval boundary | Open bounds = `INF = 9_999_999_999_999`, never NULL |
| Fact identity | **entity_id / attribute / value (+ value_num)** | `extract.Triple` maps subject/predicate/object → this at `to_candidates` |
| Repo hosting | **Local-only for now** | Git stays local under `Krishnarjunj <krishnarjunasta@gmail.com>`; CI authored but not run remotely until a remote is added |
| License | **Apache-2.0** (code) | Datasets are NOT committed; downloaded via `eval/scripts/download_*.py` |
| Conflict trust policy | **equal trust supersedes by recency; only *strictly-lower* trust is quarantined** | knowledge-updates apply by default (the common case is equal trust); poisoning resistance triggers precisely when a candidate's `trust_level` is below the incumbent's. Encoded as `PolicyConfig.equal_trust_supersedes=True`; a low NLI margin (`< uncertainty_margin`) downgrades a verdict to UNCERTAIN → quarantine |
| Forgetting model | **archive = reversible status flip; only `purge`/`redact` hard-delete (opt-in); `episodes` never decayed** | `run_decay` is `dry_run` by default; a retired fact stays in `timeline`; `restore` reconstructs the prior status from the system axis (superseded vs active); the `audit_log` record outlives a purged fact. Episodic memory is the rebuildable source of truth and is never touched by decay |

---

## Validated constraints (do not regress these)

1. **sqlite-vec rejects NULL** (and `LIKE`/`GLOB`/funcs) in `vec0` metadata filters → open-ended
   bitemporal bounds use the sentinel `INF`, never NULL, anywhere a value can reach `vec0`.
2. **Keep canonical data in normal tables; keep `vec0` lean.** Retrieve by KNN over `vec0`, then a
   single batched lookup into `facts` (`WHERE id IN (…)`) with a bitemporal/status filter applied per
   row, over-fetching k (3–5×) because post-filtering drops rows. The `vec0` query uses only `MATCH`,
   `k`, and equality `namespace_id`.
3. **nomic prefix trap:** embed stored facts with `search_document:` and queries with
   `search_query:`. Bake the prefix into the embed layer, not call sites — omitting it silently
   degrades retrieval with no error.
4. **temp-0 ≠ deterministic**, and Ollama varies run-to-run → never assert exact LLM output; test the
   validated *structure* and use record-replay cassettes.
5. **sqlite-vec is pre-v1** → pin the version; keep a tested numpy brute-force cosine fallback for
   environments where `enable_load_extension` is disabled. Both paths must return identical ordered ids.
6. **MCP SDK is mid-transition** (official v2 alpha; standalone `fastmcp` 3.0 exists) → pin `mcp<2`,
   single import path, stdio default.

---

## Pinned versions

| Dependency | Pin | Group | Why |
|---|---|---|---|
| `sqlite-vec` | `==0.1.9` | core | pre-v1, ABI not stable; re-verify against the installed binary |
| `mcp` | `>=1.2,<2` | mcp | official SDK mid-transition; one import path |
| `numpy` | `>=1.26` | core | brute-force cosine fallback + vector math |
| `ollama` | `>=0.3` | core | thin HTTP client to localhost:11434 |
| `pydantic` | `>=2.6` | core | extraction schema + MCP return types |
| `transformers` + `sentencepiece` | `>=4.40` / `>=0.2` | nli | DeBERTa-v3 NLI head |
| `torch` | `>=2.2` | nli | NLI/sentence-transformers backend (never installed in CI) |
| `sentence-transformers` | `>=2.7` | nli | BGE-384 embedding fallback |
| `vcrpy` + `pytest-recording` | `>=6.0` / `>=0.13` | dev | record-replay for the Ollama HTTP path |

CI installs only `core` + `dev` (+ `eval`). The `nli`/`torch` group is **never** installed in CI;
the only code that loads weights sits behind the cassette boundary, so weights never load in CI.

---

## Open risks

- **Local judge noise.** LongMemEval/LoCoMo were tuned for GPT-4-class judges; a local judge
  mis-scores. Mitigation: label judge-based numbers "directional, not leaderboard-comparable; our own
  harness"; the headline differentiator claims rest on the judge-free custom test set.
- **Determinism of probabilistic edges.** Mitigated by the determinism boundary: pure core with exact
  assertions; cassettes/statistical tests for the edges.
- **Hardware feasibility of large evals.** Evaluate on LongMemEval_S (~115K tokens), not _M; design
  for low tokens/query. BEAM is stretch and scores are expected to drop (that is the point of BEAM).
