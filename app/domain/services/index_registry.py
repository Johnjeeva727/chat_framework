from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from app.infrastructure.cache.redis_client import RedisClient

logger = logging.getLogger(__name__)

#lets try
class IndexRegistry:
    """
    Registry for tracking indexed documents.

    When a Redis client is provided, Redis is used as the ONLY store —
    the filesystem is never touched. This avoids all permission issues
    with bind-mounted volumes in Docker.

    When no Redis client is provided (local dev), falls back to a
    JSON file at registry_path.
    """

    def __init__(
        self,
        registry_path: str = "./data/index_registry.json",
        redis_client: RedisClient | None = None,
        redis_ttl_seconds: int | None = None,
    ) -> None:
        self._redis_client = redis_client
        self._redis_ttl_seconds = redis_ttl_seconds
        self._use_redis_only = redis_client is not None

        if self._use_redis_only:
            # Redis is available — skip filesystem entirely
            self._path = None
            self._data: Dict[str, Dict[str, Any]] = {}
            logger.info(
                "[IndexRegistry] Redis available — using Redis as primary store. "
                "Filesystem registry disabled."
            )
        else:
            # No Redis — fall back to file-backed store
            self._path = Path(registry_path)
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._data = self._load()
            logger.info(
                "[IndexRegistry] No Redis client — using file-backed store at %s",
                registry_path,
            )

    # ------------------------------------------------------------------
    # Internal file helpers (only used when Redis is NOT available)
    # ------------------------------------------------------------------

    def _load(self) -> Dict[str, Dict[str, Any]]:
        if self._path is None or not self._path.exists():
            logger.info("[IndexRegistry] Registry file not found. Starting fresh.")
            return {}

        try:
            with self._path.open("r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, dict):
                logger.info("[IndexRegistry] Loaded %s registry entries", len(data))
                return data

            logger.warning("[IndexRegistry] Invalid registry format. Resetting registry.")
            return {}

        except Exception:
            logger.exception("[IndexRegistry] Failed to load registry. Resetting.")
            return {}

    def _save(self) -> None:
        # No-op when Redis is the primary store
        if self._use_redis_only or self._path is None:
            return

        try:
            with self._path.open("w", encoding="utf-8") as f:
                json.dump(self._data, f, indent=2, ensure_ascii=False)

            logger.info("[IndexRegistry] Saved %s registry entries", len(self._data))

        except Exception:
            logger.exception("[IndexRegistry] Failed to save registry")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get(self, source: str) -> Optional[Dict[str, Any]]:
        if self._use_redis_only:
            # Redis-only path — go straight to Redis
            try:
                value = await self._redis_client.get_json(self._redis_key(source))
            except Exception:
                logger.exception(
                    "[IndexRegistry] Failed to read source=%s from redis", source
                )
                return None

            if isinstance(value, dict):
                return value
            return None

        # File-backed path
        cached = self._data.get(source)
        if cached is not None:
            return cached

        return None

    async def set(self, source: str, value: Dict[str, Any]) -> None:
        if self._use_redis_only:
            # Redis-only path — write to Redis only
            try:
                await self._redis_client.set_json(
                    self._redis_key(source),
                    value,
                    ttl_seconds=self._redis_ttl_seconds,
                )
            except Exception:
                logger.exception(
                    "[IndexRegistry] Failed to persist source=%s to redis", source
                )
            return

        # File-backed path
        self._data[source] = value
        self._save()

    async def delete(self, source: str) -> None:
        if self._use_redis_only:
            try:
                await self._redis_client.delete(self._redis_key(source))
            except Exception:
                logger.exception(
                    "[IndexRegistry] Failed to delete source=%s from redis", source
                )
            return

        # File-backed path
        if source in self._data:
            del self._data[source]
            self._save()

    def all(self) -> Dict[str, Dict[str, Any]]:
        # For Redis-only mode, return the in-memory cache populated by load_from_redis.
        # For file-backed mode, return the in-memory dict.
        return dict(self._data)

    def clear(self) -> None:
        self._data.clear()
        self._save()

    async def load_from_redis(self) -> int:
        if self._redis_client is None:
            return 0

        loaded = 0
        keys: list[str] = []
        try:
            raw_client = getattr(self._redis_client, "_client", None)
            if raw_client is not None and hasattr(raw_client, "scan_iter"):
                async for key in raw_client.scan_iter(match="index_registry:*"):
                    keys.append(str(key))
            elif hasattr(self._redis_client, "keys"):
                keys = list(await self._redis_client.keys("index_registry:*"))  # type: ignore[attr-defined]
        except Exception:
            logger.exception("[IndexRegistry] Failed scanning redis keys")
            return 0

        for key in keys:
            try:
                value = await self._redis_client.get_json(key)
            except Exception:
                logger.exception("[IndexRegistry] Failed reading redis key=%s", key)
                continue
            if not isinstance(value, dict):
                continue
            source = key.split("index_registry:", 1)[-1]
            self._data[source] = value
            loaded += 1

        if loaded:
            # In file-backed mode, persist what we loaded from Redis to disk
            self._save()

        logger.info("[IndexRegistry] Loaded %s entries from Redis", loaded)
        return loaded

    def _redis_key(self, source: str) -> str:
        return f"index_registry:{source}"