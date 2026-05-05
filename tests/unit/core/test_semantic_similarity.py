from __future__ import annotations

import pytest

from app.core.semantic_similarity import cosine_similarity, normalize_embedding


def test_cosine_similarity_returns_unit_interval_score_for_semantic_match():
    similarity = cosine_similarity([1.0, 0.0], [0.8, 0.6])

    assert similarity.score == pytest.approx(0.8)
    assert similarity.raw_score == pytest.approx(0.8)
    assert similarity.zero_vector is False


def test_normalize_embedding_flags_zero_vector():
    normalized = normalize_embedding([0.0, 0.0, 0.0])

    assert normalized.values == []
    assert normalized.zero_vector is True
    assert normalized.norm == 0.0
