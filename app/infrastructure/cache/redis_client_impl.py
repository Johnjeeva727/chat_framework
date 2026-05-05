from __future__ import annotations

import json
import logging
from typing import Any, Optional

from redis.asyncio import Redis

from app.core.settings import get_settings
from app.infrastructure.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)


class AsyncRedisClient(RedisClient):
    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        password: str | None = None,
        db: int | None = None,
        ssl: bool | None = None,
    ) -> None:
        settings = get_settings()
        self._enabled = bool(getattr(settings, "redis_enabled", False))
        self._client: Redis | None = None

        if self._enabled:
            self._client = Redis(
                host=host or settings.redis_host,
                port=port or settings.redis_port,
                password=password if password is not None else settings.redis_password,
                db=db if db is not None else getattr(settings, "redis_db", 0),
                ssl=ssl if ssl is not None else getattr(settings, "redis_ssl", False),
                decode_responses=True,
                health_check_interval=30,
                socket_keepalive=True,
            )

    @classmethod
    def from_connection_url(cls, redis_url: str) -> "AsyncRedisClient":
        instance = cls.__new__(cls)
        instance._enabled = True
        instance._client = Redis.from_url(
            redis_url,
            decode_responses=True,
            health_check_interval=30,
            socket_keepalive=True,
        )
        return instance

    @property
    def enabled(self) -> bool:
        return self._enabled and self._client is not None

    async def ping(self) -> bool:
        if not self.enabled:
            logger.info("redis_ping_skipped", extra={"enabled": False})
            return False

        try:
            ok = bool(await self._client.ping())
            logger.info("redis_ping", extra={"connected": ok})
            return ok
        except Exception:
            logger.exception("redis_ping_failed")
            return False

    async def get(self, key: str) -> Optional[str]:
        if not self.enabled:
            return None
        try:
            return await self._client.get(key)
        except Exception:
            logger.exception("redis_get_failed", extra={"key": key})
            return None

    async def get_many(self, keys: list[str]) -> list[Optional[str]]:
        if not self.enabled or not keys:
            return []
        try:
            values = await self._client.mget(keys)
            return list(values or [])
        except Exception:
            logger.exception("redis_mget_failed", extra={"key_count": len(keys)})
            return [None for _ in keys]

    async def set(
        self,
        key: str,
        value: str,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        if not self.enabled:
            return False
        try:
            result = await self._client.set(name=key, value=value, ex=ttl_seconds)
            return bool(result)
        except Exception:
            logger.exception("redis_set_failed", extra={"key": key})
            return False

    async def delete(self, key: str) -> int:
        if not self.enabled:
            return 0
        try:
            return int(await self._client.delete(key))
        except Exception:
            logger.exception("redis_delete_failed", extra={"key": key})
            return 0

    async def exists(self, key: str) -> bool:
        if not self.enabled:
            return False
        try:
            return bool(await self._client.exists(key))
        except Exception:
            logger.exception("redis_exists_failed", extra={"key": key})
            return False

    async def incr(
        self,
        key: str,
        ttl_seconds: Optional[int] = None,
    ) -> int:
        if not self.enabled:
            return 0
        try:
            value = int(await self._client.incr(key))
            if ttl_seconds:
                await self._client.expire(key, ttl_seconds)
            return value
        except Exception:
            logger.exception("redis_incr_failed", extra={"key": key})
            return 0

    async def ttl(self, key: str) -> int:
        if not self.enabled:
            return -2
        try:
            return int(await self._client.ttl(key))
        except Exception:
            logger.exception("redis_ttl_failed", extra={"key": key})
            return -2

    async def expire(self, key: str, ttl_seconds: int) -> bool:
        if not self.enabled:
            return False
        try:
            return bool(await self._client.expire(key, ttl_seconds))
        except Exception:
            logger.exception(
                "redis_expire_failed",
                extra={"key": key, "ttl_seconds": ttl_seconds},
            )
            return False

    async def get_json(self, key: str) -> Any | None:
        raw = await self.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except Exception:
            logger.exception("redis_get_json_failed", extra={"key": key})
            return None

    async def get_many_json(self, keys: list[str]) -> list[Any | None]:
        raws = await self.get_many(keys)
        payloads: list[Any | None] = []
        for key, raw in zip(keys, raws):
            if raw is None:
                payloads.append(None)
                continue
            try:
                payloads.append(json.loads(raw))
            except Exception:
                logger.exception("redis_mget_json_failed", extra={"key": key})
                payloads.append(None)
        return payloads

    async def set_json(
        self,
        key: str,
        value: Any,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        try:
            return await self.set(key, json.dumps(value), ttl_seconds=ttl_seconds)
        except Exception:
            logger.exception("redis_set_json_failed", extra={"key": key})
            return False

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            logger.info("redis_client_closed")
