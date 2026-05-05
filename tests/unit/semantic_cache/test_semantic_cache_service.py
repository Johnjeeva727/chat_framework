from __future__ import annotations

from copy import deepcopy

import pytest

from app.core.settings import get_settings
from app.metrics.providers import InMemoryMetricsProvider
from app.semantic_cache.providers import InMemoryCache
from app.semantic_cache.service import SemanticCacheService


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


class TrackingInMemoryCache(InMemoryCache):
    def __init__(self) -> None:
        super().__init__()
        self.get_json_calls = 0
        self.get_many_json_calls = 0

    async def get_json(self, key: str):
        self.get_json_calls += 1
        return await super().get_json(key)

    async def get_many_json(self, keys: list[str]):
        self.get_many_json_calls += 1
        return await super().get_many_json(keys)


@pytest.mark.asyncio
async def test_semantic_cache_service_stores_and_hits_with_metrics():
    metrics = InMemoryMetricsProvider()
    cache = SemanticCacheService(
        provider=InMemoryCache(),
        embeddings=FakeEmbeddings(),
        metrics_provider=metrics,
    )

    stored = await cache.store(
        query="leave policy",
        scope="chat:org:ORG",
        response_payload={"answer": "Use the leave policy"},
        generation_latency_ms=120.0,
    )
    assert stored is True

    match = await cache.lookup(
        query="leave policy details",
        scope="chat:org:ORG",
    )

    assert match.hit is True
    assert match.entry is not None
    assert match.entry["response_payload"]["answer"] == "Use the leave policy"
    assert match.similarity_score >= 0.9

    snapshot = metrics.snapshot()
    assert snapshot["gauges"]["semantic_cache_hit_rate"] == pytest.approx(1.0)
    assert any(key.startswith("semantic_cache_events_total|event=hit") for key in snapshot["counters"])


@pytest.mark.asyncio
async def test_semantic_cache_service_hits_for_semantic_paraphrase():
    settings = get_settings()
    original_config = deepcopy(settings.config.get("semantic_cache", {}))
    settings.config["semantic_cache"] = {
        **original_config,
        "similarity_threshold": 0.75,
        "validation_threshold": 0.8,
    }
    try:
        cache = SemanticCacheService(
            provider=InMemoryCache(),
            embeddings=SemanticParaphraseEmbeddings(),
            metrics_provider=InMemoryMetricsProvider(),
        )

        stored = await cache.store(
            query="What is meal card policy?",
            scope="chat:org:ORG",
            response_payload={"answer": "Meal card support is available for employees."},
            generation_latency_ms=90.0,
        )
        assert stored is True

        match = await cache.lookup(
            query="How does meal card help employees?",
            scope="chat:org:ORG",
        )

        assert match.hit is True
        assert match.similarity_score == pytest.approx(0.8)
        assert match.debug is not None
        assert match.debug["match"] is True
    finally:
        settings.config["semantic_cache"] = original_config


@pytest.mark.asyncio
async def test_semantic_cache_service_returns_best_score_on_threshold_miss():
    settings = get_settings()
    original_config = deepcopy(settings.config.get("semantic_cache", {}))
    settings.config["semantic_cache"] = {
        **original_config,
        "similarity_threshold": 0.85,
        "validation_threshold": 0.9,
    }
    try:
        cache = SemanticCacheService(
            provider=InMemoryCache(),
            embeddings=SemanticParaphraseEmbeddings(),
            metrics_provider=InMemoryMetricsProvider(),
        )

        await cache.store(
            query="What is meal card policy?",
            scope="chat:org:ORG",
            response_payload={"answer": "Meal card support is available for employees."},
            generation_latency_ms=90.0,
        )

        match = await cache.lookup(
            query="How does meal card help employees?",
            scope="chat:org:ORG",
        )

        assert match.hit is False
        assert match.reason == "no_semantic_match"
        assert match.similarity_score == pytest.approx(0.8)
        assert match.debug is not None
        assert match.debug["candidate_count"] == 1
        assert match.debug["match"] is False
    finally:
        settings.config["semantic_cache"] = original_config


@pytest.mark.asyncio
async def test_semantic_cache_service_reuses_warm_index_for_hot_lookup():
    settings = get_settings()
    original_config = deepcopy(settings.config.get("semantic_cache", {}))
    settings.config["semantic_cache"] = {
        **original_config,
        "similarity_threshold": 0.75,
        "validation_threshold": 0.8,
        "shortlist_limit": 4,
        "index": {
            **((original_config.get("index") or {}) if isinstance(original_config, dict) else {}),
            "provider": "faiss_hnsw",
            "hnsw_m": 16,
            "ef_search": 32,
            "refresh_interval_seconds": 60,
        },
    }
    try:
        provider = TrackingInMemoryCache()
        cache = SemanticCacheService(
            provider=provider,
            embeddings=SemanticParaphraseEmbeddings(),
            metrics_provider=InMemoryMetricsProvider(),
        )

        for index in range(12):
            await cache.store(
                query=f"What is meal card policy? variation {index}",
                scope="chat:org:ORG",
                response_payload={"answer": f"Meal card answer {index}"},
                generation_latency_ms=120.0,
            )

        await cache.lookup(
            query="How does meal card help employees?",
            scope="chat:org:ORG",
        )
        provider.get_json_calls = 0
        provider.get_many_json_calls = 0

        match = await cache.lookup(
            query="How does meal card help employees?",
            scope="chat:org:ORG",
        )

        assert match.hit is True
        assert match.lookup_latency_ms < 100.0
        assert match.debug is not None
        assert match.debug["index_provider"] in {"faiss_hnsw", "brute_force"}
        assert provider.get_json_calls == 0
        assert provider.get_many_json_calls == 0
    finally:
        settings.config["semantic_cache"] = original_config
