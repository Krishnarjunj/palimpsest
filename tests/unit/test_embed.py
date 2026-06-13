"""Embedding-layer guards (the parts that don't need weights)."""

from __future__ import annotations

import pytest

from palimpsest.embed import (
    EMBED_DIM,
    BGESentenceTransformerBackend,
    EmbeddingDimMismatch,
    NomicOllamaBackend,
    assert_compatible,
)


def test_default_dim_is_768():
    assert EMBED_DIM == 768
    assert NomicOllamaBackend().dim == 768
    assert BGESentenceTransformerBackend().dim == 384


def test_assert_compatible_passes_when_equal():
    assert_compatible(768, 768)  # no raise


def test_assert_compatible_raises_on_mismatch():
    with pytest.raises(EmbeddingDimMismatch):
        assert_compatible(384, 768)
