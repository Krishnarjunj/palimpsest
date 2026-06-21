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


def _group_turns(turns, batch_size: int):
    """Yield ``(text, occurred_at, source)`` batches for ``ingest_batch``. Batches never cross a session
    boundary (so reconciliation stays session-ordered in time) and are capped at ``batch_size`` turns.
    ``batch_size <= 1`` yields one turn per batch — exactly the per-turn ingest path — so the default is
    behaviour-preserving for every provider; larger sizes let the conflict-aware provider extract a whole
    session in one LLM call (the cost lever that makes a long-haystack benchmark tractable)."""
    size = max(1, batch_size)
    group: list[tuple[str, int | None, str | None]] = []
    cur_session = None
    for turn in turns:
        session = getattr(turn, "session", 0)
        if group and (session != cur_session or len(group) >= size):
            yield group
            group = []
        cur_session = session
        group.append((turn.text, turn.occurred_at, getattr(turn, "speaker", None)))
    if group:
        yield group


def run_benchmark(
    samples: Sequence[LocomoSample],
    provider: MemoryProvider,
    *,
    answerer: Answerer | None = None,
    judge: Judge | None = None,
    k: int = 5,
    writer: JsonlMetricsWriter | None = None,
    ingest_batch_size: int = 1,
) -> tuple[list[QueryRecord], dict[str, float]]:
    """Run ``provider`` over ``samples`` and return ``(per_query_records, aggregate_summary)``.

    ``ingest_batch_size`` groups each session's turns into batches of up to that many turns and feeds them
    to ``provider.ingest_batch`` (falling back to per-turn ``ingest`` for a provider that lacks it). The
    default of 1 is per-turn — identical to the original loop — so existing numbers are unchanged; a real
    LongMemEval run raises it so the conflict-aware provider extracts a session per LLM call."""
    answerer = answerer or extractive_answerer
    judge = judge or F1Judge()
    batcher = getattr(provider, "ingest_batch", None)
    records: list[QueryRecord] = []
    for sample in samples:
        provider.reset()
        for group in _group_turns(sample.turns, ingest_batch_size):
            if batcher is not None:
                batcher(group)
            else:  # provider predates ingest_batch — fall back to the per-turn path
                for text, occurred_at, source in group:
                    provider.ingest(text, occurred_at=occurred_at, source=source)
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


def build_provider(
    name: str, *, embedder=None, dim: int | None = None, classifier=None, extractor=None,
    open_vocab: bool = False,
) -> MemoryProvider:
    """Construct a provider by name. ``palimpsest`` needs an embedder plus a classifier and extractor;
    both default to the production seams (DeBERTa NLI + the local-LLM extractor), which load lazily — so
    construction stays weight-free and a caller can inject deterministic ones in tests. ``open_vocab``
    selects the permissive extractor (keep off-vocab predicates) for open-domain recall like LongMemEval;
    leave it False for the controlled personal-attribute vocab that makes conflict-slotting precise."""
    from .baselines import (
        FullContextProvider,
        NaiveRagProvider,
        NoMemoryProvider,
        PalimpsestProvider,
    )

    if name == "no-memory":
        return NoMemoryProvider()
    if name == "full-context":
        return FullContextProvider()
    if name == "naive-rag":
        if embedder is None:
            raise ValueError("naive-rag requires an embedder")
        return NaiveRagProvider(embedder, dim=dim)
    if name == "palimpsest":
        if embedder is None:
            raise ValueError("palimpsest requires an embedder")
        if classifier is None:  # pragma: no cover - the real NLI head needs the nli extra
            from palimpsest.nli import DebertaNliClassifier

            classifier = DebertaNliClassifier()
        if extractor is None:  # pragma: no cover - the real extractor needs Ollama
            from functools import partial

            from palimpsest.extract import extract

            extractor = partial(extract, open_vocab=open_vocab)
        return PalimpsestProvider(embedder=embedder, classifier=classifier, extractor=extractor)
    raise ValueError(f"unknown provider {name!r}")


def load_dataset(name: str, path: str):  # pragma: no cover - exercised via main / manual runs
    """Load a benchmark by name into the shared sample shape (``sample_id`` / ``turns`` / ``qa``)."""
    if name == "locomo":
        return load_locomo(path)
    if name == "longmemeval":
        from .longmemeval import load_longmemeval

        return load_longmemeval(path)
    raise ValueError(f"unknown dataset {name!r}")


_DEFAULT_DATA = {
    "locomo": "data/locomo/locomo10.json",
    "longmemeval": "data/longmemeval/longmemeval_s.json",
}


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
    parser = argparse.ArgumentParser(prog="eval.run", description="Run a memory provider on a benchmark")
    parser.add_argument("--dataset", default="locomo", choices=["locomo", "longmemeval"])
    parser.add_argument(
        "--provider", default="naive-rag",
        choices=["no-memory", "naive-rag", "full-context", "palimpsest"],
    )
    parser.add_argument("--embedder", default="hashing-bow", choices=["hashing-bow", "nomic", "bge"])
    parser.add_argument("--answerer", default="extractive", choices=["extractive", "ollama"])
    parser.add_argument("--data", default=None, help="dataset path (defaults per --dataset)")
    parser.add_argument("--out", default=None, help="output dir (defaults to out/<dataset>)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="cap samples (0 = all)")
    parser.add_argument(
        "--ingest-batch", type=int, default=16,
        help="turns per extraction call for palimpsest (1 = per-turn; higher = fewer/larger LLM calls, "
             "the lever that makes a real LongMemEval slice tractable). No-op for the other providers.",
    )
    parser.add_argument(
        "--vocab", choices=["open", "closed"], default="open",
        help="palimpsest extraction vocabulary: 'open' keeps off-vocab predicates so open-domain answers "
             "(LongMemEval) survive; 'closed' restricts to the controlled personal-attribute vocab.",
    )
    args = parser.parse_args(argv)

    samples = load_dataset(args.dataset, args.data or _DEFAULT_DATA[args.dataset])
    if args.limit:
        samples = samples[: args.limit]
    needs_embedder = args.provider in ("naive-rag", "palimpsest")
    embedder = _build_embedder(args.embedder) if needs_embedder else None
    provider = build_provider(args.provider, embedder=embedder, open_vocab=(args.vocab == "open"))
    if args.answerer == "ollama":
        from .harness import make_ollama_answerer

        answerer = make_ollama_answerer()
    else:
        answerer = extractive_answerer

    out_dir = Path(args.out or f"out/{args.dataset}")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.provider}_{args.embedder}_{args.answerer}"
    jsonl_path = out_dir / f"{tag}.jsonl"
    with JsonlMetricsWriter(jsonl_path) as writer:
        _records, summary = run_benchmark(
            samples, provider, answerer=answerer, k=args.k, writer=writer,
            ingest_batch_size=args.ingest_batch,
        )

    summary_path = out_dir / f"{tag}.summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), "utf-8")
    print(f"[{args.dataset}/{args.provider}] {json.dumps(summary, indent=2)}")
    print(f"per-query: {jsonl_path}\nsummary:   {summary_path}")


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = ["run_benchmark", "build_provider", "load_dataset"]
