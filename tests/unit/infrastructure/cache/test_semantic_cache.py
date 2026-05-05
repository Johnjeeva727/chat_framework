from __future__ import annotations

from datetime import datetime, timedelta, timezone
from copy import deepcopy

import pytest

from app.core.settings import get_settings
from app.infrastructure.cache.semantic_cache import SemanticCache


class InMemoryCacheManager:
    def __init__(self) -> None:
        self.values = {}

    async def get_json(self, key: str):
        return self.values.get(key)

    async def set_json(self, key: str, value, ttl_seconds=None):
        self.values[key] = value
        return True


class FakeEmbeddings:
    async def embed_query(self, text: str):
        lowered = (text or "").lower()
        if "leave" in lowered:
            return [1.0, 0.0, 0.0]
        if "vpn" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


class SemanticParaphraseEmbeddings:
    async def embed_query(self, text: str):
        lowered = (text or "").lower()
        if "meal card policy" in lowered:
            return [1.0, 0.0]
        if "meal card" in lowered and ("help" in lowered or "employees" in lowered):
            return [0.8, 0.6]
        return [0.0, 1.0]


@pytest.mark.asyncio
async def test_semantic_cache_stores_and_returns_matching_entry():
    cache = SemanticCache(InMemoryCacheManager(), FakeEmbeddings())

    stored = await cache.store(
        query="leave policy",
        scope="org:test",
        response_payload={"answer": "Use the leave policy"},
        generation_latency_ms=125.0,
    )
    assert stored is True

    match = await cache.lookup(query="leave policy details", scope="org:test")

    assert match.hit is True
    assert match.entry is not None
    assert match.entry["response_payload"]["answer"] == "Use the leave policy"
    assert match.semantic_match_score >= 0.9


@pytest.mark.asyncio
async def test_semantic_cache_skips_expired_entries():
    cache_manager = InMemoryCacheManager()
    cache = SemanticCache(cache_manager, FakeEmbeddings())

    await cache.store(
        query="vpn setup",
        scope="org:test",
        response_payload={"answer": "Use VPN guide"},
        generation_latency_ms=80.0,
    )

    entry_key = next(
        key for key in cache_manager.values if key.startswith("cache:semantic:entry:")
    )
    cache_manager.values[entry_key]["expires_at"] = (
        datetime.now(timezone.utc) - timedelta(seconds=1)
    ).isoformat()

    match = await cache.lookup(query="vpn setup", scope="org:test")

    assert match.hit is False
    assert match.fallback_reason in {"no_semantic_match", "validation_rejected", "no_candidates_in_scope"}


@pytest.mark.asyncio
async def test_semantic_cache_hits_for_semantic_paraphrase():
    settings = get_settings()
    original_config = deepcopy(settings.config.get("semantic_cache", {}))
    settings.config["semantic_cache"] = {
        **original_config,
        "similarity_threshold": 0.75,
        "validation_threshold": 0.8,
    }
    try:
        cache = SemanticCache(InMemoryCacheManager(), SemanticParaphraseEmbeddings())

        stored = await cache.store(
            query="What is meal card policy?",
            scope="org:test",
            response_payload={"answer": "Meal cards support employee food benefits."},
            generation_latency_ms=70.0,
        )
        assert stored is True

        match = await cache.lookup(
            query="How does meal card help employees?",
            scope="org:test",
        )

        assert match.hit is True
        assert match.semantic_match_score == pytest.approx(0.8)
        assert match.debug is not None
        assert match.debug["match"] is True
    finally:
        settings.config["semantic_cache"] = original_config
