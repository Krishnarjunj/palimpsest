# Palimpsest — Architecture

This document is the engineering source of truth for the data model, the three pipelines
(write / read / forget), and the cross-module contract that keeps the layers consistent.

---

## 1. The free stack

| Layer | Choice |
|---|---|
| Inference (extraction, consolidation, answerer) | Ollama + `qwen2.5:3b` default (small, non-reasoning); `qwen3:8b` optional (LLM judge / max-quality extraction), local |
| Embeddings | nomic-embed-text (768) via Ollama; `bge-small-en-v1.5` (384) fallback |
| Vector + relational store | SQLite + sqlite-vec (single file) |
| Contradiction classifier | DeBERTa-v3 NLI (3-class) |
| MCP layer | official `mcp` SDK FastMCP (stdio default) |

---

## 2. Data model (the reconciled schema)

Normal tables are the **source of truth** (NULL-tolerant, full SQL). The `vec0` virtual table is
kept **lean** and in sync within one transaction. Open-ended bitemporal bounds use a sentinel
integer `INF = 9_999_999_999_999` (epoch-ms), **never NULL** — because `sqlite-vec` rejects NULL
(and `LIKE`/`GLOB`/functions) in `vec0` metadata filters.

```sql
CREATE TABLE facts (
  id INTEGER PRIMARY KEY, entity_id TEXT NOT NULL, attribute TEXT NOT NULL,
  value TEXT, value_num REAL, episode_id INTEGER REFERENCES episodes(id),
  status TEXT NOT NULL DEFAULT 'active',     -- active | superseded | quarantined | archived
  confidence REAL, trust_level INTEGER NOT NULL DEFAULT 0,
  valid_from INTEGER NOT NULL, valid_to INTEGER NOT NULL DEFAULT 9999999999999,   -- sentinel ∞
  recorded_at INTEGER NOT NULL, superseded_at INTEGER NOT NULL DEFAULT 9999999999999,
  source TEXT,
  CHECK (valid_from < valid_to), CHECK (recorded_at <= superseded_at)
);
CREATE TABLE episodes (   -- append-only; NEVER destroyed by consolidation/forgetting
  id INTEGER PRIMARY KEY, external_id TEXT UNIQUE, kind TEXT NOT NULL,
  content TEXT NOT NULL, metadata TEXT, occurred_at INTEGER NOT NULL, recorded_at INTEGER NOT NULL
);
CREATE TABLE audit_log (  -- every supersede/quarantine/forget writes a reasoning record
  id INTEGER PRIMARY KEY, action TEXT NOT NULL, fact_id INTEGER, related_fact_id INTEGER,
  conflict_id INTEGER, reason TEXT NOT NULL, actor TEXT NOT NULL DEFAULT 'system', at INTEGER NOT NULL
);
CREATE TABLE conflicts (  -- the human/agent review surface
  id INTEGER PRIMARY KEY, entity_id TEXT NOT NULL, attribute TEXT NOT NULL,
  incumbent_fact_id INTEGER, candidate_fact_id INTEGER, label TEXT NOT NULL, detail TEXT NOT NULL,
  state TEXT NOT NULL DEFAULT 'open', created_at INTEGER NOT NULL, resolved_at INTEGER NOT NULL DEFAULT 9999999999999
);
CREATE TABLE fact_access ( fact_id INTEGER PRIMARY KEY, access_count INTEGER NOT NULL DEFAULT 0, last_accessed_at INTEGER NOT NULL DEFAULT 0 );

CREATE INDEX ix_facts_entity_attr ON facts(entity_id, attribute, valid_from);
CREATE INDEX ix_facts_valid       ON facts(valid_from, valid_to);
CREATE INDEX ix_facts_system      ON facts(recorded_at, superseded_at);
CREATE INDEX ix_facts_current     ON facts(entity_id, attribute) WHERE superseded_at = 9999999999999;
CREATE INDEX ix_conflicts_open    ON conflicts(entity_id, attribute) WHERE resolved_at = 9999999999999;

CREATE VIRTUAL TABLE vec_facts USING vec0(   -- lean; keyed by facts.id, kept in sync in one tx
  fact_id INTEGER PRIMARY KEY, embedding FLOAT[768] DISTANCE_METRIC=cosine,
  namespace_id INTEGER PARTITION KEY, valid_from INTEGER, valid_to INTEGER
);
```

**Canonical retrieval** is two-stage: the `vec0` KNN query (only `MATCH`, `k`, and equality
`namespace_id`) returns candidate `(fact_id, distance)` pairs ordered `distance, id` (the `id` tiebreak
guarantees determinism); those ids are then loaded from `facts` in a single batched lookup (`WHERE id IN
(…)`, not an N+1 loop) and each is passed through a bitemporal/status filter, with `k` over-fetched by
3–5× and `limit` applied *after* (because post-filtering drops rows).

---

## 3. Write path (reconciliation, where conflict-awareness lives)

```
ingest(text)
  → extract candidate (entity_id, attribute, value) facts            [local LLM, schema-constrained]
  → for each candidate:
      incumbents = same-slot active facts (structural, always)
                   ∪ top-k embedding neighbors (semantic)
      label = classify(candidate vs each incumbent)                  [NLI head]
      decision = decide(candidate, [(incumbent, classifier_result)]) [PURE, table-driven]
      apply: SUPERSEDE | QUARANTINE | MERGE | SKIP | INSERT          [+ audit record]
```

Conservative by default: uncertainty resolves to *coexist + flag*, never to deletion. Every
supersession writes an audit record with the reasoning. A single low-trust source cannot flip a
high-trust belief (poisoning resistance) — it lands `quarantined` and opens a `conflicts` row.

## 4. Read path

```
recall(query, as_of=None, k=5):
  q = embed_query(query)                                              [search_query: prefix]
  hits = store.search(q, k*overfetch, status=active [, as_of])       [KNN + batched lookup + filter]
  rank by composite = norm(sim) × exp(-λ·age) × confidence           [HALF_LIFE ≈ 180d]
  if top composite < ABSTAIN_THRESHOLD (0.45): return status="unknown"  -- abstention, not confabulation
```

For `as_of` queries, recency is anchored to `as_of`, not wall-clock, and the bitemporal filter is
`valid_from <= as_of < valid_to` (half-open, sentinel-∞, never `IS NULL`).

## 5. Forgetting job (scheduled, reversible)

Archive (soft-delete) facts that are long-superseded, or low-confidence-and-unaccessed past an age,
or past an explicit TTL. `dry_run=True` by default; `allow_hard_purge` is opt-in. **Invariant:**
decay never touches `episodes` (semantic memory is derived and rebuildable; episodic is sacred).

---

## 6. Cross-module contract (pinned in `ports.py`)

The three design passes diverged on naming; the **core engine's choices win** and `ports.py` pins
them so every layer conforms:

- **Fact identity:** `entity_id` / `attribute` / `value` (+ `value_num`), NOT subject/predicate/object.
  `extract.py`'s `Triple` maps subject→entity_id, predicate→attribute, object→value at the
  `to_candidates` boundary.
- **Time unit + sentinel:** integer epoch-ms everywhere internally; open bounds = `INF`. MCP/eval
  surfaces *render* ISO-8601 strings (and a `9999-12-31…` display sentinel) at the boundary only.
- **Retrieval primitive:** `store.search(query_embedding, …)` (KNN + batched bitemporal/status filter),
  consumed by `recall`.
- **Write entry:** `conflict.ingest_fact(CandidateFact, …)`; candidates carry their embedding.
- **Injected protocols:** `Clock` (`now_ms`), `Classifier` (`classify`), `Embedder` (`dim`,
  `embed_documents`/`embed_query`) — so the deterministic core is testable with exact assertions.
