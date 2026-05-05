from __future__ import annotations

from typing import Any

from app.core.settings import get_settings
from app.infrastructure.cache.cache_keys import auth_key
from app.infrastructure.cache.cache_manager import CacheManager
from app.infrastructure.cache.redis_client_impl import AsyncRedisClient


class AuthCache:
    def __init__(self) -> None:
        self._cache = CacheManager(AsyncRedisClient())
        self._ttl = get_settings().cache_auth_ttl_seconds

    async def get_jwks(self, issuer_name: str) -> Any | None:
        key = auth_key(f"jwks:{issuer_name}")
        return await self._cache.get_json(key)

    async def set_jwks(self, issuer_name: str, jwks_payload: Any) -> bool:
        key = auth_key(f"jwks:{issuer_name}")
        return await self._cache.set_json(key, jwks_payload, ttl_seconds=self._ttl)

    async def get_openid_config(self, issuer_name: str) -> Any | None:
        key = auth_key(f"openid:{issuer_name}")
        return await self._cache.get_json(key)

    async def set_openid_config(self, issuer_name: str, payload: Any) -> bool:
        key = auth_key(f"openid:{issuer_name}")
        return await self._cache.set_json(key, payload, ttl_seconds=self._ttl)