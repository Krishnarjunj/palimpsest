"""PalimpsestProvider — end-to-end over the conflict-aware store with injected, weight-free seams.

Proves the two behaviors that separate it from naive-rag: a knowledge-update supersedes its stale
predecessor (recall returns the new value, never the old), and recall abstains instead of confabulating
when nothing matches. Extraction and NLI are injected (a line parser and a scripted classifier), so the
whole path runs deterministically with no Ollama and no weights."""

from __future__ import annotations

from eval.baselines import PalimpsestProvider

from palimpsest.embed import HashingBowBackend
from palimpsest.ports import ClassifierResult, FactDraft, NliLabel


def _line_extractor(text: str) -> list[FactDraft]:
    """A deterministic stand-in for the LLM extractor: 'entity attribute value' → one draft."""
    entity, attribute, value = text.split(" ", 2)
    return [FactDraft(entity_id=entity, attribute=attribute, value=value, surface_form=text)]


def _provider(classifier):
    return PalimpsestProvider(
        embedder=HashingBowBackend(dim=256), classifier=classifier, extractor=_line_extractor
    )


def test_provider_reconciles_update_and_recalls_only_current():
    from fakes import StubClassifier

    classifier = StubClassifier()
    classifier.set(
        "u lives_in Paris", "u lives_in London",
        ClassifierResult(NliLabel.CONTRADICTION, score=0.95, margin=0.80),
    )
    provider = _provider(classifier)
    provider.ingest("u lives_in Paris", occurred_at=1_000)
    provider.ingest("u lives_in London", occurred_at=2_000)

    block, ids = provider.context("u lives_in")
    assert "London" in block and "Paris" not in block  # stale predecessor superseded, not retrieved
    assert len(ids) == 1


def test_provider_abstains_when_nothing_matches():
    from fakes import StubClassifier

    provider = _provider(StubClassifier())
    provider.ingest("u lives_in London", occurred_at=2_000)
    block, ids = provider.context("u dislikes anchovies")
    assert block == "" and ids == []  # abstention, not confabulation


def test_provider_reset_clears_the_store():
    from fakes import StubClassifier

    provider = _provider(StubClassifier())
    provider.ingest("u lives_in London", occurred_at=2_000)
    provider.reset()
    block, ids = provider.context("u lives_in")
    assert block == "" and ids == []


def test_build_provider_constructs_palimpsest_with_injected_seams():
    """The eval-runner wiring for `--provider palimpsest`, exercised weight-free (injected NLI/extractor
    instead of the lazy DeBERTa + Ollama defaults)."""
    from eval.run import build_provider

    from fakes import StubClassifier

    provider = build_provider(
        "palimpsest", embedder=HashingBowBackend(dim=256),
        classifier=StubClassifier(), extractor=_line_extractor,
    )
    assert provider.name == "palimpsest"
    provider.ingest("u lives_in Paris", occurred_at=1_000)
    assert provider.context("u lives_in")[0]  # the wired provider ingests and serves context
