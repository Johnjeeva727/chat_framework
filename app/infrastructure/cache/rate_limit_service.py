from __future__ import annotations

import logging
from dataclasses import dataclass

from app.core.settings import get_settings
from app.infrastructure.cache.cache_keys import rate_limit_key
from app.infrastructure.cache.cache_manager import CacheManager
from app.infrastructure.cache.redis_client_impl import AsyncRedisClient

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    current_count: int
    limit: int
    scope: str
    identifier: str
    ttl_seconds: int


class RateLimitService:
    def __init__(self, cache: CacheManager | None = None) -> None:
        self._settings = get_settings()
        self._cache = cache or CacheManager(AsyncRedisClient())

    async def increment_request_count(
        self,
        scope: str,
        identifier: str,
        ttl_seconds: int | None = None,
    ) -> int:
        key = rate_limit_key(scope, identifier)
        return await self._cache.increment_counter(
            key,
            ttl_seconds=ttl_seconds or self._settings.rate_limit_window_seconds,
        )

    async def enforce_limit(
        self,
        *,
        scope: str,
        identifier: str,
        limit: int,
        ttl_seconds: int | None = None,
    ) -> RateLimitDecision:
        ttl = ttl_seconds or self._settings.rate_limit_window_seconds
        count = await self.increment_request_count(
            scope=scope,
            identifier=identifier,
            ttl_seconds=ttl,
        )
        allowed = count <= limit
        logger.info(
            "rate_limit_checked",
            extra={
                "scope": scope,
                "identifier": identifier,
                "count": count,
                "limit": limit,
                "allowed": allowed,
                "ttl_seconds": ttl,
            },
        )
        return RateLimitDecision(
            allowed=allowed,
            current_count=count,
            limit=limit,
            scope=scope,
            identifier=identifier,
            ttl_seconds=ttl,
        )
