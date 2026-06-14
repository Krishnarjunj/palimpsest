"""Extraction normalization + candidate mapping — the pure gates between the LLM's JSON and the store.
The LLM call itself (``extract``) is not exercised here; ``normalize`` and ``to_candidates`` are."""

from __future__ import annotations

from palimpsest.extract import Triple, normalize, to_candidates


def test_normalize_resolves_synonyms_into_vocab():
    drafts = normalize([Triple(subject="Maria", predicate="company", object="Acme")])
    assert len(drafts) == 1
    d = drafts[0]
    assert d.entity_id == "Maria" and d.attribute == "works_at" and d.value == "Acme"
    assert d.surface_form == "Maria works_at Acme"


def test_normalize_drops_off_vocab_predicate():
    assert normalize([Triple(subject="Maria", predicate="enjoys_sailing", object="boats")]) == []


def test_normalize_drops_pronoun_subject():
    assert normalize([Triple(subject="he", predicate="lives_in", object="Paris")]) == []


def test_normalize_carries_polarity_for_retraction():
    drafts = normalize([Triple(subject="Maria", predicate="lives_in", object="Paris", polarity="negate")])
    assert drafts[0].polarity == "negate"


def test_to_candidates_embeds_and_maps_fields(embedder):
    drafts = normalize([Triple(subject="Maria", predicate="lives_in", object="Paris")])
    cands = to_candidates(drafts, embedder)
    assert len(cands) == 1
    c = cands[0]
    assert c.entity_id == "Maria" and c.attribute == "lives_in" and c.value == "Paris"
    assert len(list(c.embedding)) == embedder.dim


def test_to_candidates_empty_is_empty(embedder):
    assert to_candidates([], embedder) == []
