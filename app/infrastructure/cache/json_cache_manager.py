from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from app.infrastructure.cache.cache_manager import CacheManager
from app.infrastructure.cache.cache_keys import build_cache_key
from app.infrastructure.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)


class JsonCacheManager(CacheManager):
    def __init__(
        self,
        redis_client: RedisClient,
        default_ttl_seconds: int = 3600,
    ) -> None:
        super().__init__(redis_client=redis_client)
        self._redis_client = redis_client
        self._default_ttl_seconds = default_ttl_seconds

    def build_key(
        self,
        namespace: str,
        identifier: str,
        **parts: Any,
    ) -> str:
        return build_cache_key(namespace=namespace, identifier=identifier, **parts)

    async def get_json(self, key: str) -> Optional[Dict[str, Any]]:
        raw_value = await self._redis_client.get(key)
        if not raw_value:
            return None

        try:
            parsed = json.loads(raw_value)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            logger.exception("cache_json_decode_failed", extra={"key": key})
            return None

    async def set_json(
        self,
        key: str,
        value: Dict[str, Any],
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        try:
            payload = json.dumps(value)
        except TypeError:
            logger.exception("cache_json_encode_failed", extra={"key": key})
            return False

        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl_seconds
        return await self._redis_client.set(key=key, value=payload, ttl_seconds=ttl)

    async def invalidate(self, key: str) -> None:
        await self._redis_client.delete(key)
