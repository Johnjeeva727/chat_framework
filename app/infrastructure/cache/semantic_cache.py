from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.semantic_cache.providers import CacheProvider
from app.semantic_cache.service import SemanticCacheLookup, SemanticCacheService


@dataclass
class SemanticCacheMatch:
    hit: bool
    entry: Optional[Dict[str, Any]] = None
    semantic_match_score: float = 0.0
    validation_score: float = 0.0
    lookup_latency_ms: float = 0.0
    latency_improvement_ms: float = 0.0
    tokens_saved: float = 0.0
    fallback_reason: Optional[str] = None
    debug: Optional[Dict[str, Any]] = None


class _CacheManagerProvider(CacheProvider):
    def __init__(self, cache_manager) -> None:
        self._cache_manager = cache_manager

    async def get_json(self, key: str) -> Any | None:
        return await self._cache_manager.get_json(key)

    async def get_many_json(self, keys: list[str]) -> list[Any | None]:
        getter = getattr(self._cache_manager, "get_many_json", None)
        if callable(getter):
            return await getter(keys)
        values: list[Any | None] = []
        for key in keys:
            values.append(await self._cache_manager.get_json(key))
        return values

    async def set_json(
        self,
        key: str,
        value: Any,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        return await self._cache_manager.set_json(
            key,
            value,
            ttl_seconds=ttl_seconds,
        )

    async def delete(self, key: str) -> int:
        return await self._cache_manager.delete(key)


class SemanticCache:
    def __init__(self, cache_manager, embeddings) -> None:
        self._service = SemanticCacheService(
            provider=_CacheManagerProvider(cache_manager),
            embeddings=embeddings,
        )

    async def lookup(
        self,
        *,
        query: str,
        scope: str,
        context_signature: Optional[str] = None,
    ) -> SemanticCacheMatch:
        lookup = await self._service.lookup(
            query=query,
            scope=scope,
            context_signature=context_signature,
        )
        return self._to_match(lookup)

    async def store(
        self,
        *,
        query: str,
        scope: str,
        response_payload: Dict[str, Any],
        generation_latency_ms: float,
        context_signature: Optional[str] = None,
    ) -> bool:
        return await self._service.store(
            query=query,
            scope=scope,
            response_payload=response_payload,
            generation_latency_ms=generation_latency_ms,
            context_signature=context_signature,
        )

    def _to_match(self, lookup: SemanticCacheLookup) -> SemanticCacheMatch:
        return SemanticCacheMatch(
            hit=lookup.hit,
            entry=lookup.entry,
            semantic_match_score=lookup.similarity_score,
            validation_score=lookup.validation_score,
            lookup_latency_ms=lookup.lookup_latency_ms,
            latency_improvement_ms=lookup.latency_improvement_ms,
            tokens_saved=lookup.tokens_saved,
            fallback_reason=lookup.reason,
            debug=lookup.debug,
        )
