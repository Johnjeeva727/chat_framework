from __future__ import annotations

from typing import List, Optional

from app.domain.memory.session_store import SessionStore


class SessionRepository:
    def __init__(
        self,
        store: SessionStore,
        ttl_seconds: int = 86400,
    ) -> None:
        self._store = store
        self._ttl_seconds = ttl_seconds

    async def get_or_create_session(
        self,
        session_id: str | None,
        user_id: str | None,
    ) -> bool:
        if not session_id:
            raise ValueError("session_id cannot be None")

        exists = await self._store.session_exists(session_id)

        if not exists:
            await self._store.create_session(
                session_id=session_id,
                employee_code=user_id,
                ttl_seconds=self._ttl_seconds,
            )
        else:
            await self._store.touch_session(
                session_id=session_id,
                ttl_seconds=self._ttl_seconds,
            )

        if user_id:
            await self._store.map_user_to_session(
                employee_code=user_id,
                session_id=session_id,
                ttl_seconds=self._ttl_seconds,
            )

        return True

    async def append_user_message(
        self,
        session_id: str,
        message: str,
        metadata: Optional[dict] = None,
    ) -> None:
        await self._store.append_message(
            session_id=session_id,
            role="user",
            content=message,
            metadata=metadata,
            ttl_seconds=self._ttl_seconds,
        )

    async def append_assistant_message(
        self,
        session_id: str,
        message: str,
        metadata: Optional[dict] = None,
    ) -> None:
        await self._store.append_message(
            session_id=session_id,
            role="assistant",
            content=message,
            metadata=metadata,
            ttl_seconds=self._ttl_seconds,
        )

    async def get_history(self, session_id: str, limit: int = 10):
        await self._store.touch_session(
            session_id=session_id,
            ttl_seconds=self._ttl_seconds,
        )
        return await self._store.get_conversation_history(
            session_id=session_id,
            limit=limit,
        )

    async def get_user_sessions(self, user_id: str) -> List[str]:
        return await self._store.get_user_sessions(user_id)

    async def save_summary(self, session_id: str, summary: str) -> None:
        await self._store.save_summary(
            session_id=session_id,
            summary=summary,
            ttl_seconds=self._ttl_seconds,
        )

    async def get_summary(self, session_id: str) -> Optional[str]:
        return await self._store.get_summary(session_id)
