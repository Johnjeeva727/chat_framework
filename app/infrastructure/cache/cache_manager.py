from __future__ import annotations

import json
import logging
from typing import Any, Optional, Awaitable, Callable

from app.core.settings import get_settings
from app.infrastructure.cache.redis_client import RedisClient
from app.observability.metrics import record_cache_hit

logger = logging.getLogger(__name__)


class CacheManager:
    def __init__(self, redis_client: RedisClient) -> None:
        self._redis = redis_client
        self._settings = get_settings()

    async def get_json(self, key: str) -> Any | None:
        try:
            value = await self._redis.get_json(key)
            hit = value is not None

            record_cache_hit(hit)

            logger.info(
                "cache_lookup",
                extra={
                    "cache_key": key,
                    "cache_hit": hit,
                },
            )
            return value

        except Exception:
            record_cache_hit(False)
            logger.exception(
                "cache_lookup_failed",
                extra={"cache_key": key},
            )
            return None

    async def get_many_json(self, keys: list[str]) -> list[Any | None]:
        if not keys:
            return []
        try:
            values = await self._redis.get_many_json(keys)
            logger.info(
                "cache_bulk_lookup",
                extra={
                    "cache_key_count": len(keys),
                    "cache_hits": sum(1 for value in values if value is not None),
                },
            )
            return values
        except Exception:
            logger.exception(
                "cache_bulk_lookup_failed",
                extra={"cache_key_count": len(keys)},
            )
            return [None for _ in keys]

    async def set_json(
        self,
        key: str,
        value: Any,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        ttl = ttl_seconds or self._settings.cache_default_ttl_seconds

        try:
            ok = await self._redis.set_json(key, value, ttl_seconds=ttl)

            logger.info(
                "cache_store",
                extra={
                    "cache_key": key,
                    "ttl_seconds": ttl,
                    "success": ok,
                },
            )
            return ok

        except Exception:
            logger.exception(
                "cache_store_failed",
                extra={
                    "cache_key": key,
                    "ttl_seconds": ttl,
                },
            )
            return False

    async def delete(self, key: str) -> int:
        try:
            deleted = await self._redis.delete(key)
            logger.info(
                "cache_delete",
                extra={
                    "cache_key": key,
                    "deleted": deleted,
                },
            )
            return deleted
        except Exception:
            logger.exception(
                "cache_delete_failed",
                extra={"cache_key": key},
            )
            return 0

    async def exists(self, key: str) -> bool:
        try:
            exists = await self._redis.exists(key)
            logger.info(
                "cache_exists",
                extra={
                    "cache_key": key,
                    "exists": exists,
                },
            )
            return exists
        except Exception:
            logger.exception(
                "cache_exists_failed",
                extra={"cache_key": key},
            )
            return False

    async def ttl(self, key: str) -> int:
        try:
            ttl_value = await self._redis.ttl(key)
            logger.info(
                "cache_ttl",
                extra={
                    "cache_key": key,
                    "ttl_seconds": ttl_value,
                },
            )
            return ttl_value
        except Exception:
            logger.exception(
                "cache_ttl_failed",
                extra={"cache_key": key},
            )
            return -2

    async def increment_counter(
        self,
        key: str,
        ttl_seconds: Optional[int] = None,
    ) -> int:
        try:
            value = await self._redis.incr(key, ttl_seconds=ttl_seconds)
            logger.info(
                "cache_counter_increment",
                extra={
                    "cache_key": key,
                    "counter_value": value,
                    "ttl_seconds": ttl_seconds,
                },
            )
            return value
        except Exception:
            logger.exception(
                "cache_counter_increment_failed",
                extra={"cache_key": key},
            )
            return 0

    async def get_or_set_json(
        self,
        key: str,
        loader: Callable[[], Awaitable[Any]],
        ttl_seconds: Optional[int] = None,
    ) -> tuple[Any, bool]:
        cached = await self.get_json(key)
        if cached is not None:
            return cached, True

        value = await loader()
        await self.set_json(key, value, ttl_seconds=ttl_seconds)
        return value, False
