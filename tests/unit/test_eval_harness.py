"""Harness-piece tests: the extractive answerer, providers, judges, and the BoW embedder."""

from __future__ import annotations

from eval.baselines import FullContextProvider, NaiveRagProvider, NoMemoryProvider
from eval.harness import answer, extractive_answerer
from eval.judge import ExactMatchJudge, F1Judge

from palimpsest.embed import HashingBowBackend

# -- answerer --------------------------------------------------------------------------------------


def test_extractive_answerer_picks_most_relevant_line():
    # The extractive answerer is lexical (a weight-free floor), so the question must share words
    # with the target line — "move to for work" overlaps the Paris line, not the tea line.
    ctx = "Alice likes tea.\nAlice moved to Paris for work.\nBob plays chess."
    res = extractive_answerer("Where did Alice move to for work?", ctx)
    assert "Paris" in res.text and not res.abstained


def test_extractive_answerer_abstains_on_empty_context():
    res = extractive_answerer("anything?", "")
    assert res.abstained and res.text == ""


def test_answer_defaults_to_extractive():
    res = answer("q", "the answer line\nanother line")
    assert isinstance(res.text, str) and res.prompt_tokens > 0


# -- judges ----------------------------------------------------------------------------------------


def test_exact_match_judge_normalizes():
    assert ExactMatchJudge().correct("q", "Paris.", "paris") is True
    assert ExactMatchJudge().correct("q", "London", "paris") is False


def test_f1_judge_threshold():
    j = F1Judge(threshold=0.5)
    assert j.correct("q", "data scientist", "data scientist") is True
    assert j.correct("q", "completely different", "data scientist") is False


# -- BoW embedder ----------------------------------------------------------------------------------


def test_hashing_bow_lexical_similarity():
    import numpy as np

    emb = HashingBowBackend(dim=256)
    a = np.asarray(emb.embed_query("alice moved to paris for work"))
    b = np.asarray(emb.embed_query("alice moved to paris for a job"))
    c = np.asarray(emb.embed_query("the weather is cold in winter"))
    assert float(a @ b) > float(a @ c)  # lexical overlap ⇒ higher cosine
    assert list(emb.embed_query("x")) == list(emb.embed_documents(["x"])[0])


# -- providers -------------------------------------------------------------------------------------


def test_no_memory_provider_returns_empty():
    p = NoMemoryProvider()
    p.ingest("anything")
    assert p.context("q") == ("", [])


def test_full_context_provider_concatenates():
    p = FullContextProvider()
    p.ingest("line one")
    p.ingest("line two")
    block, ids = p.context("q")
    assert block == "line one\nline two" and len(ids) == 2


def test_naive_rag_retrieves_relevant_utterance():
    p = NaiveRagProvider(HashingBowBackend(dim=256))
    p.ingest("Alice moved to Paris for her new job.")
    p.ingest("Bob enjoys hiking on weekends in the mountains.")
    p.ingest("Alice adopted a golden retriever named Max.")
    block, ids = p.context("Where did Alice move for her job?", k=1)
    assert "Paris" in block and len(ids) == 1


def test_naive_rag_reset_clears_memory():
    p = NaiveRagProvider(HashingBowBackend(dim=128))
    p.ingest("something memorable")
    p.reset()
    block, ids = p.context("something", k=3)
    assert block == "" and ids == []
