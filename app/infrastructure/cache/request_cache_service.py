from __future__ import annotations

import logging
from typing import Any

from app.core.settings import get_settings
from app.infrastructure.cache.cache_manager import CacheManager
from app.infrastructure.cache.request_cache_policy import CacheDecision, RequestCachePolicy

logger = logging.getLogger(__name__)


class RequestCacheService:
    def __init__(self, cache_manager: CacheManager) -> None:
        settings = get_settings()
        self._cache = cache_manager
        self._policy = RequestCachePolicy(
            default_ttl_seconds=settings.cache_default_ttl_seconds,
            tool_ttl_seconds=settings.cache_tool_ttl_seconds,
            rag_ttl_seconds=settings.cache_rag_ttl_seconds,
            ttl_by_class=settings.cache_ttl_by_class,
        )

    def classify(
        self,
        *,
        message: str,
        user_id: str | None,
        org_id: str | None,
        route: str = "chat",
    ) -> CacheDecision:
        decision = self._policy.classify(
            message=message,
            user_id=user_id,
            org_id=org_id,
            route=route,
        )
        logger.info(
            "cache_classified",
            extra={
                "cache_class": decision.cache_class,
                "cacheable": decision.cacheable,
                "bypass_reason": decision.bypass_reason,
                "route": route,
            },
        )
        return decision

    async def get(self, decision: CacheDecision) -> Any | None:
        if not decision.cacheable or not decision.cache_key:
            return None
        return await self._cache.get_json(decision.cache_key)

    async def set(self, decision: CacheDecision, value: Any) -> bool:
        if not decision.cacheable or not decision.cache_key:
            return False
        return await self._cache.set_json(
            decision.cache_key,
            value,
            ttl_seconds=decision.ttl_seconds,
        )
