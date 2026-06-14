"""Text → candidate facts, via a schema-constrained local LLM.

Ollama is called with ``format=Extraction.model_json_schema()`` and ``temperature=0, seed=42``. The
schema guarantees JSON *shape*, not truthfulness — ``normalize`` is the second gate: it resolves the
predicate-synonym map, drops off-vocab predicates and unresolved pronouns (logged), and records
polarity so "no longer X" becomes a retraction. ``to_candidates`` maps surviving ``Triple``s onto the
``entity_id`` / ``attribute`` / ``value`` contract and embeds the surface form.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from .ports import CandidateFact, Embedder, FactDraft

#: Controlled snake_case predicate vocabulary (extend as cases demand). Off-vocab rows are dropped.
PREDICATE_VOCAB: frozenset[str] = frozenset(
    {
        "lives_in",
        "works_at",
        "job_title",
        "born_in",
        "has_pet",
        "owns",
        "likes",
        "dislikes",
        "married_to",
        "studied_at",
        "age",
        "email",
        "phone",
        "favorite_food",
    }
)

#: Maps common surface predicates onto the controlled vocabulary.
PREDICATE_SYNONYMS: dict[str, str] = {
    "city": "lives_in",
    "lives": "lives_in",
    "residence": "lives_in",
    "employer": "works_at",
    "company": "works_at",
    "role": "job_title",
    "title": "job_title",
    "occupation": "job_title",
    "pet": "has_pet",
    "spouse": "married_to",
    "wife": "married_to",
    "husband": "married_to",
}


class Triple(BaseModel):
    """One extracted fact, in the model's natural subject/predicate/object framing."""

    subject: str
    predicate: str
    object: str
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    polarity: Literal["affirm", "negate"] = "affirm"


class Extraction(BaseModel):
    facts: list[Triple] = Field(default_factory=list)


# ``/no_think`` keeps reasoning models (qwen3) from emitting a long think-trace before the JSON — without
# it, schema-constrained decoding can balloon to tens of thousands of tokens per call. ``num_predict``
# is a hard backstop on the same failure mode.
_EXTRACT_PROMPT = (
    "Extract the durable facts stated in the message as subject/predicate/object triples. Use a short "
    "snake_case predicate. Include only facts that are actually asserted — skip questions, opinions, and "
    "hypotheticals. If a fact is negated ('no longer', 'stopped'), set polarity to 'negate'.\n\n"
    "Message: {text} /no_think"
)
_EXTRACT_OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 1024}


def _parse_extraction(content: str | None) -> list[FactDraft]:
    """Decode the model's JSON into drafts, tolerating an empty or malformed response (a reasoning model
    can return ``''`` when it exhausts its budget) — a bad turn yields no facts, never a crash."""
    text = (content or "").strip()
    if not text:
        return []
    try:
        return normalize(Extraction.model_validate_json(text).facts)
    except ValidationError:
        return []


def extract(text: str, *, client: object | None = None, model: str = "qwen3:8b") -> list[FactDraft]:
    """Run schema-constrained extraction and normalize. Returns normalized :class:`FactDraft`s.

    ``client`` is any object exposing Ollama's ``chat`` (the real ``ollama`` module by default, lazily
    imported; a fake in tests). The call is pinned to ``temperature=0, seed=42``, capped at
    ``num_predict`` tokens, and constrained to :meth:`Extraction.model_json_schema`, so the JSON *shape*
    is guaranteed; :func:`normalize` is the truthfulness gate that follows (off-vocab predicates and
    unresolved pronouns are dropped). An empty/invalid response degrades to no facts, not an exception."""
    if client is None:  # pragma: no cover - needs Ollama
        import ollama

        client = ollama
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": _EXTRACT_PROMPT.format(text=text)}],
        format=Extraction.model_json_schema(),
        options=_EXTRACT_OPTIONS,
    )
    return _parse_extraction(response["message"]["content"])


#: Bare pronouns we refuse as entity ids — an unresolved coreference must not become a fact subject.
_PRONOUNS: frozenset[str] = frozenset({"he", "she", "it", "they", "i", "you", "we", "him", "her", "them"})


def _surface(entity_id: str, attribute: str, value: str | None) -> str:
    return " ".join(part for part in (entity_id, attribute, value) if part)


def normalize(triples: list[Triple]) -> list[FactDraft]:
    """Apply the synonym map, drop off-vocab predicates and unresolved pronouns, carry polarity.

    The schema guarantees JSON *shape*; this is the truthfulness gate. A predicate is lowercased and
    spaces become underscores, then resolved through :data:`PREDICATE_SYNONYMS`; anything still outside
    :data:`PREDICATE_VOCAB` is dropped, as is any triple whose subject is empty or a bare pronoun."""
    drafts: list[FactDraft] = []
    for triple in triples:
        predicate = triple.predicate.strip().casefold().replace(" ", "_")
        predicate = PREDICATE_SYNONYMS.get(predicate, predicate)
        if predicate not in PREDICATE_VOCAB:
            continue
        subject = triple.subject.strip()
        if not subject or subject.casefold() in _PRONOUNS:
            continue
        value = triple.object.strip() or None
        drafts.append(
            FactDraft(
                entity_id=subject,
                attribute=predicate,
                value=value,
                confidence=triple.confidence,
                polarity=triple.polarity,
                surface_form=_surface(subject, predicate, value),
            )
        )
    return drafts


def to_candidates(drafts: list[FactDraft], embedder: Embedder) -> list[CandidateFact]:
    """Embed each draft's surface form and map onto the entity_id/attribute/value contract."""
    surfaces = [d.surface_form or _surface(d.entity_id, d.attribute, d.value) for d in drafts]
    embeddings = embedder.embed_documents(surfaces) if surfaces else []
    candidates: list[CandidateFact] = []
    for draft, embedding in zip(drafts, embeddings, strict=True):
        candidates.append(
            CandidateFact(
                entity_id=draft.entity_id,
                attribute=draft.attribute,
                embedding=embedding,
                value=draft.value,
                value_num=draft.value_num,
                confidence=draft.confidence,
                polarity=draft.polarity,
                source=draft.source,
                surface_form=draft.surface_form,
                occurred_at=draft.occurred_at,
                episode_id=draft.episode_id,
            )
        )
    return candidates


__all__ = [
    "PREDICATE_VOCAB",
    "PREDICATE_SYNONYMS",
    "Triple",
    "Extraction",
    "extract",
    "normalize",
    "to_candidates",
]
