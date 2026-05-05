from __future__ import annotations

from typing import Any, Optional, Awaitable, Callable


class NoOpCacheManager:
    """
    Safe fallback when cache is disabled.
    """

    async def get_json(self, key: str) -> Any | None:
        return None

    async def set_json(
        self,
        key: str,
        value: Any,
        ttl_seconds: Optional[int] = None,
    ) -> bool:
        return False

    async def delete(self, key: str) -> int:
        return 0

    async def exists(self, key: str) -> bool:
        return False

    async def ttl(self, key: str) -> int:
        return -2

    async def increment_counter(
        self,
        key: str,
        ttl_seconds: Optional[int] = None,
    ) -> int:
        return 0

    async def get_or_set_json(
        self,
        key: str,
        loader: Callable[[], Awaitable[Any]],
        ttl_seconds: Optional[int] = None,
    ) -> tuple[Any, bool]:
        value = await loader()
        return value, False
