from __future__ import annotations

import pytest

from app.domain.memory.follow_up_service import FollowUpService


class FakeEmbeddings:
    async def embed_query(self, text: str):
        lowered = (text or "").lower()
        if "relocation" in lowered or "india" in lowered:
            return [1.0, 1.0]
        return [0.0, 1.0]


class SimilarityEmbeddings:
    async def embed_query(self, text: str):
        lowered = (text or "").lower()
        if "meal card policy" in lowered:
            return [1.0, 0.0]
        if "meal card" in lowered and ("help" in lowered or "employees" in lowered):
            return [0.8, 0.6]
        return [0.0, 1.0]


@pytest.mark.asyncio
async def test_follow_up_service_merges_previous_context_for_follow_up_query():
    service = FollowUpService(embeddings=FakeEmbeddings())
    history = [
        {"role": "user", "content": "What is the relocation policy for Poland?"},
        {"role": "assistant", "content": "The Poland policy depends on band and grade."},
    ]

    analysis = await service.analyze(
        "What about India?",
        history,
        summary="The conversation is about relocation policy.",
    )

    assert analysis.is_follow_up is True
    assert "Previous question: What is the relocation policy for Poland?" in analysis.effective_query
    assert "Follow-up question: What about India?" in analysis.effective_query


@pytest.mark.asyncio
async def test_follow_up_service_uses_shared_similarity_scoring():
    service = FollowUpService(embeddings=SimilarityEmbeddings())
    history = [
        {"role": "user", "content": "What is meal card policy?"},
        {"role": "assistant", "content": "Meal cards support employee food benefits."},
    ]

    analysis = await service.analyze(
        "How does meal card help employees?",
        history,
    )

    assert analysis.similarity_score == pytest.approx(0.8)
