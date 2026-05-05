from __future__ import annotations

from app.core.settings import get_settings
from app.infrastructure.cache.redis_client_impl import AsyncRedisClient
from app.metrics.factory import get_metrics_provider
from app.semantic_cache.providers import InMemoryCache, RedisCache
from app.semantic_cache.service import SemanticCacheService


def get_semantic_cache_service(embeddings) -> SemanticCacheService | None:
    settings = get_settings()
    cfg = settings.config.get("semantic_cache", {}) if isinstance(settings.config, dict) else {}
    enabled = bool(cfg.get("enabled", getattr(settings, "semantic_cache_enabled", True)))
    if not enabled:
        return None

    provider_name = str(
        getattr(settings, "semantic_cache_provider", None)
        or cfg.get("provider")
        or ("redis" if getattr(settings, "redis_enabled", False) else "in_memory")
    ).strip().lower()

    if provider_name == "redis" and bool(getattr(settings, "redis_enabled", False)):
        provider = RedisCache(AsyncRedisClient())
    else:
        provider = InMemoryCache()

    return SemanticCacheService(
        provider=provider,
        embeddings=embeddings,
        metrics_provider=get_metrics_provider(),
    )
