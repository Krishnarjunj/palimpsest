"""Benchmark run driver.

Drives a :class:`~eval.harness.MemoryProvider` over a set of conversations: ingest every turn, then
for each question time the retrieval and the answer, score with token-F1 and the judge, and log a
:class:`~eval.metrics.QueryRecord`. The same driver serves every baseline — only the provider differs
— which is what makes "lift over baseline" a fair comparison.

``run_benchmark`` is deterministic given a deterministic provider/answerer/judge and is unit-tested
offline. ``main`` is the manual local job that points it at a real dataset (and, optionally, an
Ollama-backed answerer/embedder).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from .harness import Answerer, MemoryProvider, extractive_answerer
from .judge import F1Judge, Judge
from .locomo import LocomoSample, iter_questions, load_locomo
from .metrics import JsonlMetricsWriter, QueryRecord, aggregate, token_f1


def run_benchmark(
    samples: Sequence[LocomoSample],
    provider: MemoryProvider,
    *,
    answerer: Answerer | None = None,
    judge: Judge | None = None,
    k: int = 5,
    writer: JsonlMetricsWriter | None = None,
) -> tuple[list[QueryRecord], dict[str, float]]:
    """Run ``provider`` over ``samples`` and return ``(per_query_records, aggregate_summary)``."""
    answerer = answerer or extractive_answerer
    judge = judge or F1Judge()
    records: list[QueryRecord] = []
    for sample in samples:
        provider.reset()
        for turn in sample.turns:
            provider.ingest(turn.text, occurred_at=turn.occurred_at, source=turn.speaker)
        for query_id, question, gold, _category in iter_questions([sample]):
            t0 = perf_counter()
            context, retrieved_ids = provider.context(question, k=k)
            t1 = perf_counter()
            ans = answerer(question, context)
            t2 = perf_counter()
            rec = QueryRecord(
                query_id=query_id,
                provider=provider.name,
                question=question,
                predicted=ans.text,
                gold=gold,
                correct=judge.correct(question, ans.text, gold),
                abstained=ans.abstained,
                f1=token_f1(ans.text, gold),
                retrieved_ids=retrieved_ids,
                prompt_tokens=ans.prompt_tokens,
                completion_tokens=ans.completion_tokens,
                total_tokens=ans.prompt_tokens + ans.completion_tokens,
                retrieval_ms=(t1 - t0) * 1000.0,
                generation_ms=(t2 - t1) * 1000.0,
                e2e_ms=(t2 - t0) * 1000.0,
            )
            if writer is not None:
                writer.write(rec)
            records.append(rec)
    return records, aggregate(records)


def build_provider(name: str, *, embedder=None, dim: int | None = None) -> MemoryProvider:
    """Construct a baseline provider by name."""
    from .baselines import FullContextProvider, NaiveRagProvider, NoMemoryProvider

    if name == "no-memory":
        return NoMemoryProvider()
    if name == "full-context":
        return FullContextProvider()
    if name == "naive-rag":
        if embedder is None:
            raise ValueError("naive-rag requires an embedder")
        return NaiveRagProvider(embedder, dim=dim)
    raise ValueError(f"unknown provider {name!r}")


def _build_embedder(name: str):  # pragma: no cover - exercised via main / manual runs
    if name == "hashing-bow":
        from palimpsest.embed import HashingBowBackend

        return HashingBowBackend()
    if name == "nomic":
        from palimpsest.embed import NomicOllamaBackend

        return NomicOllamaBackend()
    if name == "bge":
        from palimpsest.embed import BGESentenceTransformerBackend

        return BGESentenceTransformerBackend()
    raise ValueError(f"unknown embedder {name!r}")


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - manual benchmark job
    parser = argparse.ArgumentParser(prog="eval.run", description="Run a memory baseline on LoCoMo")
    parser.add_argument("--provider", default="naive-rag", choices=["no-memory", "naive-rag", "full-context"])
    parser.add_argument("--embedder", default="hashing-bow", choices=["hashing-bow", "nomic", "bge"])
    parser.add_argument("--answerer", default="extractive", choices=["extractive", "ollama"])
    parser.add_argument("--data", default="data/locomo/locomo10.json")
    parser.add_argument("--out", default="out/locomo")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="cap samples (0 = all)")
    args = parser.parse_args(argv)

    samples = load_locomo(args.data)
    if args.limit:
        samples = samples[: args.limit]
    embedder = _build_embedder(args.embedder) if args.provider == "naive-rag" else None
    provider = build_provider(args.provider, embedder=embedder)
    if args.answerer == "ollama":
        from .harness import make_ollama_answerer

        answerer = make_ollama_answerer()
    else:
        answerer = extractive_answerer

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{args.provider}_{args.embedder}_{args.answerer}.jsonl"
    with JsonlMetricsWriter(jsonl_path) as writer:
        _records, summary = run_benchmark(samples, provider, answerer=answerer, k=args.k, writer=writer)

    summary_path = out_dir / f"{args.provider}_{args.embedder}_{args.answerer}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), "utf-8")
    print(f"[{args.provider}] {json.dumps(summary, indent=2)}")
    print(f"per-query: {jsonl_path}\nsummary:   {summary_path}")


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = ["run_benchmark", "build_provider"]
