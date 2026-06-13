"""Text → candidate facts, via a schema-constrained local LLM.

Ollama is called with ``format=Extraction.model_json_schema()`` and ``temperature=0, seed=42``. The
schema guarantees JSON *shape*, not truthfulness — ``normalize`` is the second gate: it resolves the
predicate-synonym map, drops off-vocab predicates and unresolved pronouns (logged), and records
polarity so "no longer X" becomes a retraction. ``to_candidates`` maps surviving ``Triple``s onto the
``entity_id`` / ``attribute`` / ``value`` contract and embeds the surface form.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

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


def extract(text: str, *, client: object | None = None, model: str = "qwen3:8b") -> list[FactDraft]:
    """Run schema-constrained extraction and normalize. Returns normalized :class:`FactDraft`s."""
    raise NotImplementedError


def normalize(triples: list[Triple]) -> list[FactDraft]:
    """Apply the synonym map, drop off-vocab predicates and unresolved pronouns, carry polarity."""
    raise NotImplementedError


def to_candidates(drafts: list[FactDraft], embedder: Embedder) -> list[CandidateFact]:
    """Embed each draft's surface form and map onto the entity_id/attribute/value contract."""
    raise NotImplementedError


__all__ = [
    "PREDICATE_VOCAB",
    "PREDICATE_SYNONYMS",
    "Triple",
    "Extraction",
    "extract",
    "normalize",
    "to_candidates",
]
