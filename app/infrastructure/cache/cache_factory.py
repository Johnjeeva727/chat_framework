from __future__ import annotations

import os

from app.core.settings import get_settings
from app.infrastructure.cache.cache_manager import CacheManager
from app.infrastructure.cache.json_cache_manager import JsonCacheManager
from app.infrastructure.cache.noop_cache_manager import NoOpCacheManager
from app.infrastructure.cache.redis_client_impl import AsyncRedisClient


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y", "on"}


def get_cache_manager() -> CacheManager:
    settings = get_settings()
    cache_cfg = settings.config.get("cache", {}) or {}

    enabled = _to_bool(os.getenv("CACHE_ENABLED", cache_cfg.get("enabled", True)))
    if not enabled:
        return NoOpCacheManager()

    redis_url = os.getenv("REDIS_URL")

    if redis_url:
        redis_client = AsyncRedisClient.from_connection_url(redis_url)
    else:
        redis_client = AsyncRedisClient()

    return JsonCacheManager(
        redis_client=redis_client,
        default_ttl_seconds=int(cache_cfg.get("ttl_seconds", 3600)),
    )
