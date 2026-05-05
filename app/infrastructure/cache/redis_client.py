from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional


class RedisClient(ABC):
    @abstractmethod
    async def get(self, key: str) -> Optional[str]:
        raise NotImplementedError

    @abstractmethod
    async def get_many(self, keys: list[str]) -> list[Optional[str]]:
        raise NotImplementedError

    @abstractmethod
    async def set(
        self,
        key: str,
        value: str,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def delete(self, key: str) -> int:
        raise NotImplementedError

    @abstractmethod
    async def exists(self, key: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def incr(
        self,
        key: str,
        ttl_seconds: Optional[int] = None,
    ) -> int:
        raise NotImplementedError

    @abstractmethod
    async def ttl(self, key: str) -> int:
        raise NotImplementedError

    @abstractmethod
    async def expire(self, key: str, ttl_seconds: int) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def ping(self) -> bool:
        raise NotImplementedError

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
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError
