import json
import logging
from datetime import datetime

from app.core.settings import get_settings
from app.domain.memory.session_memory_schema import SessionMemory
from app.domain.memory.user_memory_schema import UserMemory
from app.domain.memory.memory_constants import (
    SESSION_MEMORY_KEY,
    USER_MEMORY_KEY,
)

logger = logging.getLogger(__name__)

class MemoryManager:

    def __init__(self, redis_client):
        self.redis = redis_client
        self._settings = get_settings()

    # -----------------------------
    # Keys
    # -----------------------------
    def _session_key(self, session_id: str) -> str:
        return SESSION_MEMORY_KEY.format(session_id=session_id)

    def _user_key(self, user_id: str) -> str:
        return USER_MEMORY_KEY.format(user_id=user_id)

    # -----------------------------
    # Session Memory
    # -----------------------------
    async def get_session_memory(self, session_id: str) -> SessionMemory:
        key = self._session_key(session_id)

        try:
            data = await self.redis.get(key)

            if data:
                # 🔥 FIX: Redis returns bytes
                if isinstance(data, bytes):
                    data = data.decode("utf-8")

                logger.info(
                "session_memory_hit",
                extra={
                    "component": "MemoryManager",
                    "cache_key": key,
                    "ttl_policy": self._settings.session_memory_ttl_seconds,
                },
            )
                return SessionMemory(**json.loads(data))

            logger.info(
                "session_memory_miss",
                extra={
                    "component": "MemoryManager",
                    "cache_key": key,
                    "ttl_policy": self._settings.session_memory_ttl_seconds,
                },
            )

        except Exception as e:
            logger.warning(
                "session_memory_get_failed",
                extra={"component": "MemoryManager", "cache_key": key, "error": str(e)},
            )

        # Create new memory if not found
        memory = SessionMemory(
            session_id=session_id,
            created_at=str(datetime.utcnow()),
        )

        await self.save_session_memory(memory)
        return memory

    async def save_session_memory(self, memory: SessionMemory):
        memory.updated_at = str(datetime.utcnow())
        key = self._session_key(memory.session_id)

        try:
            payload = json.dumps(memory.dict())

            # ✅ Save
            await self.redis.set(key, payload)

            # ✅ TTL
            try:
                await self.redis.expire(key, self._settings.session_memory_ttl_seconds)
            except Exception:
                logger.warning(
                    "expire_not_supported",
                    extra={"component": "MemoryManager", "cache_key": key},
                )

            logger.info(
                "session_memory_saved",
                extra={"component": "MemoryManager", "cache_key": key},
            )

        except Exception as e:
            logger.error(
                "session_memory_set_failed",
                extra={"component": "MemoryManager", "cache_key": key, "error": str(e)},
            )

    # -----------------------------
    # User Memory
    # -----------------------------
    async def get_user_memory(
        self,
        user_id: str,
        employee_code: str | None = None,
    ) -> UserMemory:
        key = self._user_key(user_id)

        try:
            data = await self.redis.get(key)

            if data:
                # 🔥 FIX: Redis returns bytes
                if isinstance(data, bytes):
                    data = data.decode("utf-8")

                logger.info(
                "user_memory_hit",
                extra={
                    "component": "MemoryManager",
                    "cache_key": key,
                    "ttl_policy": self._settings.user_memory_ttl_seconds,
                },
            )
                return UserMemory(**json.loads(data))

            logger.info(
                "user_memory_miss",
                extra={
                    "component": "MemoryManager",
                    "cache_key": key,
                    "ttl_policy": self._settings.user_memory_ttl_seconds,
                },
            )

        except Exception as e:
            logger.warning(
                "user_memory_get_failed",
                extra={"component": "MemoryManager", "cache_key": key, "error": str(e)},
            )

        # Create new memory
        memory = UserMemory(
            user_id=user_id,
            employee_code=employee_code,
            created_at=str(datetime.utcnow()),
        )

        await self.save_user_memory(memory)
        return memory

    async def save_user_memory(self, memory: UserMemory):
        memory.updated_at = str(datetime.utcnow())
        key = self._user_key(memory.user_id)

        try:
            payload = json.dumps(memory.dict())

            # ✅ Save
            await self.redis.set(key, payload)

            # ✅ TTL
            try:
                await self.redis.expire(key, self._settings.user_memory_ttl_seconds)
            except Exception:
                logger.warning(
                    "expire_not_supported",
                    extra={"component": "MemoryManager", "cache_key": key},
                )

            logger.info(
                "user_memory_saved",
                extra={"component": "MemoryManager", "cache_key": key},
            )

        except Exception as e:
            logger.error(
                "user_memory_set_failed",
                extra={"component": "MemoryManager", "cache_key": key, "error": str(e)},
            )
