from __future__ import annotations

from typing import Any, Dict, List, Optional
from uuid import uuid4
from datetime import datetime, timezone

from app.core.settings import get_settings
from app.domain.memory.session_store import SessionStore
from app.infrastructure.cache.redis_client_impl import AsyncRedisClient


class RedisSessionStore(SessionStore):
    def __init__(self, redis_client: Optional[AsyncRedisClient] = None) -> None:
        self._redis = redis_client or AsyncRedisClient()
        self._settings = get_settings()
        self._ttl = self._settings.session_ttl_seconds
        self._history_limit = max(1, self._settings.session_history_turn_limit) * 2

    def _session_key(self, session_id: str) -> str:
        return f"session:{session_id}:data"

    def _user_sessions_key(self, employee_code: str) -> str:
        return f"user:{employee_code}:sessions"

    async def create_session(
        self,
        session_id: str,
        employee_code: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        payload = {
            "session_id": session_id,
            "employee_code": employee_code,
            "metadata": metadata or {},
            "history": [],
            "summary": None,
        }
        ttl = ttl_seconds or self._ttl
        await self._redis.set_json(self._session_key(session_id), payload, ttl_seconds=ttl)

        if employee_code:
            await self.map_user_to_session(employee_code, session_id, ttl_seconds=ttl)

    async def session_exists(self, session_id: str) -> bool:
        return await self._redis.exists(self._session_key(session_id))

    async def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        return await self._redis.get_json(self._session_key(session_id))

    async def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        session = await self.get_session(session_id)
        if not session:
            return

        history = session.get("history", [])
        history.append(
            {
                "message_id": uuid4().hex,
                "role": role,
                "content": content,
                "metadata": metadata or {},
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

        if len(history) > self._history_limit:
            history = history[-self._history_limit:]

        session["history"] = history
        ttl = ttl_seconds or self._ttl
        await self._redis.set_json(self._session_key(session_id), session, ttl_seconds=ttl)

    async def get_conversation_history(
        self,
        session_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        session = await self.get_session(session_id)
        if not session:
            return []

        history = session.get("history", [])
        history_limit = max(1, limit) * 2
        return history[-history_limit:]

    async def map_user_to_session(
        self,
        employee_code: str,
        session_id: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        key = self._user_sessions_key(employee_code)
        current = await self._redis.get_json(key) or []

        if session_id not in current:
            current.append(session_id)

        ttl = ttl_seconds or self._ttl
        await self._redis.set_json(key, current, ttl_seconds=ttl)

    async def get_user_sessions(self, employee_code: str) -> List[str]:
        return await self._redis.get_json(self._user_sessions_key(employee_code)) or []

    async def save_summary(
        self,
        session_id: str,
        summary: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        session = await self.get_session(session_id)
        if not session:
            return

        session["summary"] = summary
        ttl = ttl_seconds or self._ttl
        await self._redis.set_json(self._session_key(session_id), session, ttl_seconds=ttl)

    async def get_summary(self, session_id: str) -> Optional[str]:
        session = await self.get_session(session_id)
        if not session:
            return None
        return session.get("summary")

    async def touch_session(
        self,
        session_id: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        session = await self.get_session(session_id)
        if not session:
            return

        ttl = ttl_seconds or self._ttl
        await self._redis.set_json(self._session_key(session_id), session, ttl_seconds=ttl)

    async def clear_session(self, session_id: str) -> None:
        session = await self.get_session(session_id)
        if session and session.get("employee_code"):
            employee_code = session["employee_code"]
            key = self._user_sessions_key(employee_code)
            current = await self._redis.get_json(key) or []
            current = [sid for sid in current if sid != session_id]
            await self._redis.set_json(key, current, ttl_seconds=self._ttl)

        await self._redis.delete(self._session_key(session_id))
