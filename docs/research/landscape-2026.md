# Agent-Memory Landscape 2026 — Research Brief for Palimpsest

> Prepared June 2026 to inform Palimpsest's HTML report and positioning. Every claim is cited
> inline; where a source is contested or I could not fully verify a number, it is flagged
> explicitly. Benchmark scores are **judge-dependent** — read the caveats in §3 before quoting any.

Palimpsest in one line: a **conflict-aware, bitemporal memory layer for AI agents** on a 100%
free/local stack (Ollama `qwen2.5:3b` + `nomic-embed-text` + SQLite/sqlite-vec + DeBERTa-v3 NLI),
exposed over MCP (6 tools). Its thesis is that the field is strong on the **read path** (retrieve
relevant chunks) and weak on the **write/update path** (decide what to store, reconcile against
existing beliefs, retire stale facts) — and that write-path gap is the root of *memory
hallucination*: an agent confidently serving a fact that was already superseded.

---

## 1. Competitive frameworks

The market splits into three layers: **(a) production memory services/SDKs** (Mem0, Zep, Letta,
Cognee, LangMem), **(b) research systems** (A-MEM, Memary, and a wave of 2025–26 papers), and
**(c) the benchmarks** everyone tunes against (§3). The dominant pattern is an **extract → store →
update** loop where an LLM decides ADD / UPDATE / DELETE / NOOP. Almost all of them are read-path
optimizers; the write path is where they diverge — and where most are thin.

### Mem0
- **What it is:** the most widely adopted standalone memory layer; ~48k GitHub stars, $24M Series A
  (Oct 2025). Strong production focus and marketing engine.
- **Memory model:** hybrid — vector store + knowledge graph + key-value, used simultaneously. 20+
  vector backends (Qdrant, Chroma, Weaviate, pgvector, Pinecone, etc.).
- **Update/contradiction/temporal:** Yes, this is its core. An LLM extraction phase pulls facts;
  an update phase issues **ADD / UPDATE / DELETE / NOOP** with "conflict detection and resolution"
  when integrating into the graph. This is *LLM-judged* reconciliation, not a typed temporal model
  or a formal resolution policy. No two-axis bitemporal store.
- **License:** Apache-2.0 (open source) + a managed cloud.
- Sources: [Mem0 paper (arXiv 2504.19413)](https://arxiv.org/pdf/2504.19413),
  [State of AI Agent Memory 2026](https://mem0.ai/blog/state-of-ai-agent-memory-2026).

### Zep / Graphiti
- **What it is:** the most direct conceptual competitor on *temporal* claims. Zep is a managed
  memory service; **Graphiti** is its open-source temporal-knowledge-graph engine (20k+ stars).
- **Memory model:** temporal knowledge graph. Nodes = entities; **edges = facts with validity
  windows**; episodes = raw provenance; custom ontology via Pydantic types.
- **Update/contradiction/temporal:** Strong. "Explicit bi-temporal tracking with automatic fact
  invalidation." When a new fact contradicts an old one, the system **closes the old fact's
  validity window rather than deleting it** ("old facts are invalidated — not deleted; query
  what's true now, or what was true at any point in time"). This is the *closest prior art* to
  Palimpsest's differentiators (see §2 for the bitemporal contrast — Zep's two axes are
  **valid-time** of the fact and **ingestion/transaction-time** when it was observed).
- **License:** Graphiti is Apache-2.0; Zep cloud is commercial.
- Sources: [Zep paper (arXiv 2501.13956)](https://arxiv.org/abs/2501.13956),
  [Graphiti repo](https://github.com/getzep/graphiti),
  [Neo4j on Graphiti](https://neo4j.com/blog/developer/graphiti-knowledge-graph-memory/).

### Letta (formerly MemGPT)
- **What it is:** a framework for **stateful** agents with persistent self-managed memory; the
  MemGPT open-source project folded into Letta.
- **Memory model:** OS-inspired tiers — **Core Memory** (in-context "RAM" blocks the agent
  edits), **Recall Memory** (searchable conversation history, "disk cache"), **Archival Memory**
  (long-term store queried via tools, "cold storage"). The agent manages its own memory via tool
  calls.
- **Update/contradiction/temporal:** The *agent* rewrites its own memory blocks; there is **no
  typed contradiction detector, no temporal versioning, no formal resolution policy**. Updates are
  whatever the LLM decides to overwrite — i.e., exactly the silent-overwrite risk Palimpsest avoids.
- **License:** Apache-2.0.
- Sources: [Letta — Agent Memory](https://www.letta.com/blog/agent-memory/),
  [Mem0 vs Letta (Vectorize)](https://vectorize.io/articles/mem0-vs-letta).

### Cognee
- **What it is:** open-source "memory control plane" / AI-memory platform; ~14k stars, $7.5M seed.
- **Memory model:** unified graph + vector + relational metadata via its **ECL / Cognify pipeline**
  (Extract → Cognify/Codify → Load), with auto-generated ontology grounding. Ships an MCP server.
- **Update/contradiction/temporal:** Graph evolves as data is added; ontology-grounded. I did **not
  find** evidence of an explicit contradiction classifier or a true bitemporal two-axis store —
  treat its "self-improving memory" as graph re-derivation, not typed fact reconciliation. (Flag:
  unverified on contradiction/temporal specifics.)
- **License:** Apache-2.0.
- Sources: [Cognee repo](https://github.com/topoteretes/cognee),
  [Cognee MCP](https://www.cognee.ai/blog/cognee-news/introducing-cognee-mcp).

### LangMem (LangChain)
- **What it is:** an SDK for agent long-term memory; integrates natively with LangGraph's store but
  is storage/framework-agnostic.
- **Memory model:** cognitive-science framing — **Semantic** (facts/triples), **Episodic** (past
  interactions), **Procedural** (learned instructions baked into prompts). Works over vector DBs,
  KV, Postgres.
- **Update/contradiction/temporal:** Provides extraction + memory consolidation hooks, but **no
  built-in contradiction detection, trust model, or bitemporal versioning**. It's primitives, not a
  reconciliation engine.
- **License:** open source (MIT, part of LangChain ecosystem). (Flag: confirm exact license text
  before publishing.)
- Sources: [LangMem launch](https://www.langchain.com/blog/langmem-sdk-launch),
  [LangMem concepts](https://langchain-ai.github.io/langmem/concepts/conceptual_guide/).

### A-MEM (research, arXiv 2502.12110)
- **What it is:** a **Zettelkasten-inspired** agentic memory system. New memories become atomic
  "notes" with contextual descriptions, keywords, tags; the system dynamically **links** notes and
  lets new notes **trigger evolution** of older notes' attributes.
- **Update/contradiction/temporal:** "Memory evolution" updates existing notes, but it's
  similarity-driven re-organization, **not** typed contradiction detection or two-axis time travel.
  No trust/provenance defense.
- **License:** research code (check repo). Source:
  [A-MEM (arXiv 2502.12110)](https://arxiv.org/abs/2502.12110).

### Memary (research/OSS)
- **What it is:** open-source memory layer for autonomous agents, built on **Neo4j** knowledge
  graphs with a Memory Stream + Entity Knowledge Store and recursive (depth-2, multi-hop) retrieval.
- **Update/contradiction/temporal:** entity-centric KG recall; **no** explicit contradiction
  classifier, trust model, or bitemporal versioning surfaced.
- **License:** open source (GitHub). Source: [Memary repo](https://github.com/kingjulio8238/Memary).

### Others worth a line
- **MemMachine, ByteRover, Hindsight, Memobase, MemMachine v0.2, OpenAI Memory** — a 2026 wave of
  benchmark-leading services (see §3 scores). Mostly retrieval/ranking systems chasing LongMemEval/
  LoCoMo. ByteRover and Hindsight post the strongest LongMemEval numbers (§3); none publicly market
  a *true bitemporal + typed-contradiction + reversible-forgetting + trust* combination.
- **Neo4j-labs `agent-memory`, agentralabs `agentic-memory`** — graph-native memory with MCP
  servers; the agentralabs project notably advertises "facts, decisions, reasoning chains,
  corrections" + an MCP server (a partial overlap with the write-path framing).
- Survey landscape: ["Memory in the Age of AI Agents" paper list](https://github.com/Shichun-Liu/Agent-Memory-Paper-List),
  [Awesome-GraphMemory](https://github.com/DEEP-PolyU/Awesome-GraphMemory).

---

## 2. Bitemporal modeling — and why it actually matters here

**Two orthogonal time axes** ([Snodgrass terminology; SQL:2011](https://en.wikipedia.org/wiki/Temporal_database)):

- **Valid time** — the period a fact is true *in the real world* (e.g., "Alice works at Acme from
  2023-01 to 2024-06").
- **Transaction / system time** — the period the fact was *stored and believed current by the
  system* (when the DB learned it; when it was later corrected/superseded).

**Lineage:** the valid-time / transaction-time vocabulary comes from **Richard Snodgrass** (TSQL2,
1995). It was partly adopted into **SQL:2011** (ISO/IEC 9075), which standardized **system-versioned
tables** (transaction time) and **application-time periods** (valid time), enabling bitemporal
support in DB2, Oracle, MariaDB, etc. Martin Fowler's "Bitemporal History" is the canonical plain-
English write-up.
Sources: [Temporal database (Wikipedia)](https://en.wikipedia.org/wiki/Temporal_database),
[SQL:2011 temporal (PostgreSQL wiki)](https://wiki.postgresql.org/wiki/SQL2011Temporal),
[Fowler — Bitemporal History](https://martinfowler.com/articles/bitemporal-history.html).

**Why it matters for agent memory:** an agent must answer two different questions — *"what is true
now?"* and *"what did I believe at time T?"* — and must handle **retroactive corrections** (a fact
was wrong, fix it without erasing the audit trail). Single-axis "timestamp the fact" systems can
answer the first but not the second; they conflate "the world changed" with "we learned we were
wrong." Bitemporal separates those, which is exactly what auditability, debugging an agent's past
decision, and right-to-be-forgotten compliance require.

**Honest contrast with Zep/Graphiti (important — this is where to be precise, not boastful):** Zep
**already markets bitemporal**. Its edges carry a fact validity window **plus** an ingestion/
transaction time, and it does automatic fact invalidation (close the window, don't delete). So
Palimpsest's claim must **not** be "we invented bitemporal memory" or "we're the only bitemporal
system." The defensible differences are:
1. **Substrate & footprint:** Graphiti is a graph engine (typically Neo4j-class backends);
   Palimpsest is a **single-file SQLite + sqlite-vec** store on a 100% local/free stack tuned for
   16 GB RAM. Different operational class.
2. **Contradiction mechanism:** Graphiti's invalidation is LLM-driven graph maintenance; Palimpsest
   uses a **dedicated DeBERTa-v3 NLI head** (entail/contradict/neutral) feeding a **table-driven
   resolution policy** (supersede / quarantine / merge / skip / coexist / retract) — a typed,
   inspectable decision, not a prompt judgment.
3. **Trust/poisoning as a first-class gate** (§ below) and **reversible forgetting** as an explicit
   surface — neither is Graphiti's headline.

Net: position bitemporality as **table stakes Palimpsest implements rigorously and combines with
contradiction + trust + forgetting**, not as a unique invention. Zep is the proof that the axis
matters; Palimpsest's edge is the *combination* and the *local/free + judge-free-evidence* angle.

---

## 3. Benchmarks (and why scores are slippery)

### LongMemEval (Adobe Research; ICLR 2025; arXiv 2410.10813)
- **What it measures:** long-term memory of chat assistants — **500 questions, seven question
  types, five abilities**: information extraction, multi-session reasoning, **knowledge updates**,
  **temporal reasoning**, and **abstention** (decline when info was never stated / false premise).
- **Question-type counts (500 total):** 70 single-session-user, 56 single-session-assistant, 30
  single-session-preference, 133 multi-session, **78 knowledge-update**, **133 temporal-reasoning**.
- **Sizes:** **LongMemEval_S ≈ 115K tokens** per question (~30–40 sessions);
  **LongMemEval_M ≈ 500 sessions** (~1.5M tokens). _S is the standard headline; _M is the stress test.
- **Why it's the right benchmark for Palimpsest:** it is one of the **few** benchmarks that
  explicitly scores **knowledge-update** and **abstention** — the exact write-path behaviors
  Palimpsest is built around. LoCoMo notably does **not** test knowledge updates (see below).
- **Representative scores (treat as judge-dependent, not gospel):** the original paper shows
  long-context LLMs drop **30–60%** on _S, and GPT-4o-class systems land **~30–70%** depending on
  setup. By 2026, leaderboards are crowded and high: Mem0's token-efficient algorithm claims
  **~94.4%**; ByteRover **~92.2%**; Hindsight **~89.6–91.4%**; Zep **~71–75%**; OpenAI Memory
  **~52.9%**. These come from vendor blogs with **different judges, prompts, and answer models** —
  do not compare across them as if they were one leaderboard.
- Sources: [LongMemEval site](https://xiaowu0162.github.io/long-mem-eval/),
  [paper](https://arxiv.org/abs/2410.10813),
  [Mem0 benchmarks 2026](https://mem0.ai/blog/ai-memory-benchmarks-in-2026),
  [ByteRover post](https://www.byterover.dev/blog/benchmark_ai_agent_memory_real_production_byterover_top_market_accuracy_longmemeval).

### LoCoMo (Long-Term Conversational Memory)
- **What it measures:** QA over very long, multi-session, sometimes multimodal conversations
  (~19 sessions, ~9K+ tokens avg). Tests cross-session recall, temporal facts, causal/event
  reasoning.
- **Known criticisms (cite these — they protect you):**
  - **Gold-answer quality issues** — multiple imperfect/inaccurate gold answers.
  - **Mostly single-hop** — ~97% of oracle traces are single-hop, so exact-match retrieval is
    rewarded; LLM-generated dialogue is keyword-rich vs. real speech.
  - **No knowledge-update evaluation** — a core long-term-memory ability is simply absent.
  - **Most sessions fit in modern context windows**, weakening the "long-term" premise; plus
    documented technical errors.
- **Scores:** Mem0 reports **~91.6–92.5** on LoCoMo. **Big caveat / the most useful single fact in
  this brief:** Zep's widely cited **84%** LoCoMo claim was challenged by Mem0 (Deshraj, May 2025);
  a corrected re-evaluation put it at **58.44% ± 0.20**, attributing the gap to counting excluded
  adversarial questions in the numerator (~+25.6 pts), an inconsistent baseline prompt/template, and
  reporting a single run vs. 10-run averages. This is a clean, citable example of **how noisy and
  contested these numbers are.**
- Sources: [LoCoMo overview](https://www.emergentmind.com/topics/locomo),
  [Zep 84% dispute (zep-papers issue #5)](https://github.com/getzep/zep-papers/issues/5),
  [Locomo-Plus critique (arXiv 2602.10715)](https://arxiv.org/html/2602.10715v1).

> **Headline takeaway for the report:** benchmark numbers are **judge-dependent and adversarially
> contested**. Palimpsest's choice of **judge-free, exact-assertion tests + ablations** is a
> *feature*, not a shortcoming — it sidesteps exactly the credibility problem this section documents.

---

## 4. Why agent memory / context engineering matters in late 2026 (defensible points)

1. **MCP is now the integration standard, so a memory layer should speak MCP.** ~97M monthly
   downloads by Mar 2026 (970x in 18 months), 10k+ active public servers, donated to the Linux
   Foundation's Agentic AI Foundation (Dec 2025), first-party support across Anthropic/OpenAI/
   Google/Microsoft/GitHub/Cursor. Memory delivered as an MCP server is portable across every one of
   these hosts. ([MCP adoption stats](https://www.digitalapplied.com/blog/mcp-adoption-statistics-2026-model-context-protocol),
   [MCP 2026 roadmap](https://blog.modelcontextprotocol.io/posts/2026-mcp-roadmap/))
2. **"Context engineering" replaced "prompt engineering" as the production discipline,** and memory
   is its long-term tier. Curating *what tokens reach the model* — not bigger windows — is the 2026
   consensus. ([Meta-Intelligence guide](https://www.meta-intelligence.tech/en/insight-context-engineering))
3. **Context rot makes long-horizon agents fail without external memory.** Anthropic's "context
   rot"; reports that **11 of 12 models drop below 50% of short-context performance past ~32K
   tokens.** Long-running agents must offload to a durable, reconciled store — and reconcile it, or
   they reload stale beliefs. ([Agent context engineering 2026](https://agentmarketcap.ai/blog/2026/04/11/agent-context-engineering-sliding-windows-memory-2026))
4. **The shift from RAG-only to memory.** RAG retrieves documents; memory must *decide what to
   keep, update, and forget over time*. Running full 2M-token context every call is ~10x the cost of
   RAG + 50K relevant context, so selective, reconciled memory wins on both quality and cost.
5. **Memory poisoning is now a named, active threat class — and it directly validates Palimpsest's
   trust axis.** 2025–26 work (MINJA, NeurIPS 2025, >95% injection success via query-only
   interaction; MemoryGraft) shows agents treat retrieved memories as ground truth with **no
   provenance checks**. The recommended defenses are *exactly* Palimpsest's design: **provenance +
   trust scoring + trust-aware retrieval + contradiction-based filtering**, so a low-trust source
   can't flip a high-trust belief. ([MINJA / memory poisoning survey, arXiv 2606.04329](https://arxiv.org/html/2606.04329v1),
   [Memory poisoning attack/defense, arXiv 2601.05504](https://arxiv.org/html/2601.05504v2))

---

## 5. Portfolio framing — what impresses senior engineers / ML hiring managers

**What signals seniority (lean into these):**
- **A sharp, contrarian thesis** ("the field over-builds the read path; the write path is where
  memory hallucination lives") backed by a concrete mechanism, not vibes.
- **Systems design depth:** a typed, table-driven resolution policy; a two-axis temporal store in a
  single-file embedded DB; a clean MCP seam; injected-fakes testing so CI runs weight-free. This
  reads as someone who has shipped, not just demoed.
- **Honest, judge-free evaluation:** exact-assertion contradiction/poisoning test set + **ablations
  that quantify each component's contribution** (reconciliation +0.400, trust +0.200, abstention
  +0.200). Ablations are the single most credible artifact — they prove causality, not correlation.
- **Engaging the literature accurately:** citing Snodgrass/SQL:2011, naming Zep as prior art for
  bitemporal, and knowing the LoCoMo/Zep score dispute shows research literacy and intellectual
  honesty — both rare and both heavily weighted by ML interviewers.

**Pitfalls to avoid (each maps to something in this brief):**
- **Don't claim SOTA on LongMemEval/LoCoMo.** The numbers are vendor-reported, judge-dependent, and
  actively disputed (the 84% → 58.44% Zep correction). Chasing them with a small local model is a
  losing, low-credibility game.
- **Don't claim to have invented bitemporal memory.** Zep markets it; Snodgrass defined it in the
  '90s. Claim *rigorous implementation + novel combination*, not invention.
- **Don't overstate "beats Mem0."** Palimpsest's README already says it isn't trying to win that
  leaderboard — keep that discipline in the report.
- **Don't hide the runtime-gated status.** "Implemented + CI-green with fakes; needs live weights
  for real-benchmark numbers" is honest and fine; pretending the headline benchmark number exists
  would be the one thing that sinks credibility.

---

## How to position Palimpsest

**True niche:** the **write/update path** of agent memory, delivered as a **local-first, $0,
single-file, MCP-native** layer with **four reconciliation guarantees** — bitemporal versioning,
typed contradiction detection + a non-silent resolution policy, reversible forgetting, and
trust-based poisoning resistance — **proven by judge-free ablations**.

**What to claim (all defensible):**
- "Most memory frameworks optimize retrieval; Palimpsest treats every write as **reconciliation, not
  append**." (Mem0/Letta/LangMem evidence supports this.)
- "It combines **bitemporal time-travel + NLI-typed contradiction resolution + reversible forgetting
  + per-fact trust** in one local, free, MCP-exposed store — a combination no single competitor
  ships." (True as of this research; phrase as *combination*, not *each part is unique*.)
- "Its **trust + contradiction** design is precisely the defense the 2025–26 memory-poisoning
  literature recommends." (Strongly supported.)
- "Evidence is **judge-free** — exact-assertion tests + ablations — deliberately sidestepping the
  noisy, contested LLM-judged leaderboards." (Supported by the Zep/LoCoMo dispute.)

**What NOT to claim:** SOTA benchmark numbers; inventing bitemporal memory; being the only temporal
system (Zep exists); beating Mem0 on LoCoMo/LongMemEval. Frame the missing real-slice benchmark
number as *unmeasured, not unbuilt*.

**One-sentence positioning:** *Palimpsest is the local-first, free, MCP-native memory layer that
gets the write path right — versioning, reconciling, forgetting, and defending beliefs over two
time axes — and proves each piece with judge-free ablations instead of chasing contested
leaderboards.*

---

## Feature comparison matrix

Honest cells: ✓ = first-class/built-in, partial = present but limited or LLM-judged/implicit,
✗ = not a feature. "Local/free" = can run fully offline at $0.

| Framework | Memory model | Fact update / reconciliation | Contradiction detection | Bitemporal / time-travel | Forgetting | Poisoning / trust | Local / free | MCP |
|---|---|---|---|---|---|---|---|---|
| **Palimpsest** | Vector + relational (SQLite/sqlite-vec); typed facts | ✓ table-driven policy (supersede/quarantine/merge/skip/coexist/retract), never silent | ✓ DeBERTa-v3 NLI (entail/contradict/neutral) | ✓ true two-axis (valid + system), `as_of` time travel | ✓ first-class, reversible (decay/archive/restore/purge/redact) | ✓ per-fact trust; low-trust can't flip high-trust (quarantined) | ✓ 100% local/free | ✓ 6 tools |
| **Mem0** | Vector + graph + KV (hybrid) | ✓ LLM ADD/UPDATE/DELETE/NOOP, "conflict detection" | partial (LLM-judged, no typed NLI) | partial (timestamps; not two-axis bitemporal) | partial (DELETE/NOOP; not a reversible forgetting surface) | ✗ no per-fact trust gate | partial (OSS self-host; cloud paid) | ✓ (server available) |
| **Zep / Graphiti** | Temporal knowledge graph (edges = facts w/ validity windows) | ✓ automatic fact invalidation (close window, don't delete) | partial (LLM-driven graph maintenance) | ✓ bi-temporal (valid + ingestion); markets time-travel | partial (invalidation/history, not a forgetting/RTBF surface) | partial (provenance via episodes; no trust-gate flip-protection marketed) | partial (Graphiti OSS; Zep cloud paid) | partial (community/MCP integrations) |
| **Letta (MemGPT)** | Tiered: Core/Recall/Archival blocks | partial (agent self-edits blocks — can silently overwrite) | ✗ | ✗ | ✗ (overwrite, no reversible decay) | ✗ | ✓ OSS self-host | ✓ (Letta + MCP) |
| **Cognee** | Graph + vector + relational; ontology (ECL) | partial (graph re-derivation) | ✗ (not surfaced) | ✗ (unverified) | ✗ (not surfaced) | ✗ | ✓ OSS self-host | ✓ MCP server |
| **LangMem** | Semantic / Episodic / Procedural primitives | partial (extraction + consolidation hooks) | ✗ | ✗ | partial (consolidation, not RTBF) | ✗ | ✓ OSS, any backend | partial (via LangChain/host) |
| **A-MEM** | Zettelkasten notes + dynamic links | partial (note "evolution" by similarity) | ✗ | ✗ | ✗ | ✗ | ✓ research code | ✗ |
| **Memary** | Neo4j knowledge graph; memory stream | partial (entity KG recall) | ✗ | ✗ | ✗ | ✗ | ✓ OSS (needs Neo4j) | ✗ |

> Cells marked "unverified"/"not surfaced" mean I found no positive evidence in primary sources, not
> definitive proof of absence. Re-check Cognee (contradiction/temporal) and LangMem (license) before
> publishing hard claims.

---

## Sources

**Frameworks**
- Mem0 paper — https://arxiv.org/pdf/2504.19413
- Mem0, State of AI Agent Memory 2026 — https://mem0.ai/blog/state-of-ai-agent-memory-2026
- Mem0, AI Memory Benchmarks 2026 — https://mem0.ai/blog/ai-memory-benchmarks-in-2026
- Zep paper (arXiv 2501.13956) — https://arxiv.org/abs/2501.13956
- Graphiti repo — https://github.com/getzep/graphiti
- Neo4j on Graphiti — https://neo4j.com/blog/developer/graphiti-knowledge-graph-memory/
- Letta — Agent Memory — https://www.letta.com/blog/agent-memory/
- Mem0 vs Letta (Vectorize) — https://vectorize.io/articles/mem0-vs-letta
- Cognee repo — https://github.com/topoteretes/cognee
- Cognee MCP — https://www.cognee.ai/blog/cognee-news/introducing-cognee-mcp
- LangMem launch — https://www.langchain.com/blog/langmem-sdk-launch
- LangMem concepts — https://langchain-ai.github.io/langmem/concepts/conceptual_guide/
- A-MEM (arXiv 2502.12110) — https://arxiv.org/abs/2502.12110
- Memary repo — https://github.com/kingjulio8238/Memary
- ByteRover LongMemEval post — https://www.byterover.dev/blog/benchmark_ai_agent_memory_real_production_byterover_top_market_accuracy_longmemeval
- "Memory in the Age of AI Agents" paper list — https://github.com/Shichun-Liu/Agent-Memory-Paper-List
- Awesome-GraphMemory — https://github.com/DEEP-PolyU/Awesome-GraphMemory

**Bitemporal**
- Temporal database (Wikipedia) — https://en.wikipedia.org/wiki/Temporal_database
- SQL:2011 temporal (PostgreSQL wiki) — https://wiki.postgresql.org/wiki/SQL2011Temporal
- Fowler — Bitemporal History — https://martinfowler.com/articles/bitemporal-history.html

**Benchmarks**
- LongMemEval site — https://xiaowu0162.github.io/long-mem-eval/
- LongMemEval paper (arXiv 2410.10813) — https://arxiv.org/abs/2410.10813
- LoCoMo overview — https://www.emergentmind.com/topics/locomo
- Zep 84% LoCoMo dispute (zep-papers issue #5) — https://github.com/getzep/zep-papers/issues/5
- Locomo-Plus critique (arXiv 2602.10715) — https://arxiv.org/html/2602.10715v1

**2026 relevance / MCP / context engineering / poisoning**
- MCP adoption stats 2026 — https://www.digitalapplied.com/blog/mcp-adoption-statistics-2026-model-context-protocol
- MCP 2026 roadmap — https://blog.modelcontextprotocol.io/posts/2026-mcp-roadmap/
- Model Context Protocol (Wikipedia) — https://en.wikipedia.org/wiki/Model_Context_Protocol
- Context engineering guide (Meta-Intelligence) — https://www.meta-intelligence.tech/en/insight-context-engineering
- Agent context engineering 2026 — https://agentmarketcap.ai/blog/2026/04/11/agent-context-engineering-sliding-windows-memory-2026
- Memory poisoning survey (arXiv 2606.04329) — https://arxiv.org/html/2606.04329v1
- Memory poisoning attack/defense (arXiv 2601.05504) — https://arxiv.org/html/2601.05504v2

> **Reliability note:** several 2026 benchmark figures and adoption stats come from vendor blogs and
> secondary aggregators, not peer-reviewed primaries. They are directionally useful for "what good
> looks like" but should be quoted with the judge-dependence caveat in §3. Primary/strongest sources
> here are the arXiv papers (LongMemEval, Zep, Mem0, A-MEM, poisoning), the Snodgrass/SQL:2011
> references, the Graphiti repo, and the zep-papers issue #5 dispute thread.
