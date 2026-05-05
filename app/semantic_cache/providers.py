from __future__ import annotations

import asyncio
import copy
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from typing import Any

from app.infrastructure.cache.redis_client import RedisClient


class CacheProvider(ABC):
    @abstractmethod
    async def get_json(self, key: str) -> Any | None:
        raise NotImplementedError

    @abstractmethod
    async def get_many_json(self, keys: list[str]) -> list[Any | None]:
        raise NotImplementedError

    @abstractmethod
    async def set_json(
        self,
        key: str,
        value: Any,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def delete(self, key: str) -> int:
        raise NotImplementedError


class InMemoryCache(CacheProvider):
    def __init__(self) -> None:
        self._values: dict[str, Any] = {}
        self._expires_at: dict[str, datetime | None] = {}
        self._lock = asyncio.Lock()

    async def get_json(self, key: str) -> Any | None:
        async with self._lock:
            expiry = self._expires_at.get(key)
            if expiry is not None and expiry <= datetime.now(timezone.utc):
                self._values.pop(key, None)
                self._expires_at.pop(key, None)
                return None
            value = self._values.get(key)
            return copy.deepcopy(value) if value is not None else None

    async def get_many_json(self, keys: list[str]) -> list[Any | None]:
        async with self._lock:
            now = datetime.now(timezone.utc)
            values: list[Any | None] = []
            for key in keys:
                expiry = self._expires_at.get(key)
                if expiry is not None and expiry <= now:
                    self._values.pop(key, None)
                    self._expires_at.pop(key, None)
                    values.append(None)
                    continue
                value = self._values.get(key)
                values.append(copy.deepcopy(value) if value is not None else None)
            return values

    async def set_json(
        self,
        key: str,
        value: Any,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        async with self._lock:
            self._values[key] = copy.deepcopy(value)
            if ttl_seconds is None:
                self._expires_at[key] = None
            else:
                self._expires_at[key] = datetime.now(timezone.utc) + timedelta(seconds=int(ttl_seconds))
            return True

    async def delete(self, key: str) -> int:
        async with self._lock:
            existed = key in self._values
            self._values.pop(key, None)
            self._expires_at.pop(key, None)
            return 1 if existed else 0


class RedisCache(CacheProvider):
    def __init__(self, redis_client: RedisClient) -> None:
        self._redis_client = redis_client

    async def get_json(self, key: str) -> Any | None:
        return await self._redis_client.get_json(key)

    async def get_many_json(self, keys: list[str]) -> list[Any | None]:
        return await self._redis_client.get_many_json(keys)

    async def set_json(
        self,
        key: str,
        value: Any,
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        return await self._redis_client.set_json(
            key,
            value,
            ttl_seconds=ttl_seconds,
        )

    async def delete(self, key: str) -> int:
        return await self._redis_client.delete(key)
