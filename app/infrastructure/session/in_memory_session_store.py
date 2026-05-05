from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import uuid4

from app.core.settings import get_settings
from app.domain.memory.session_store import SessionStore


class InMemorySessionStore(SessionStore):
    def __init__(self) -> None:
        settings = get_settings()
        self._store: Dict[str, Dict[str, Any]] = {}
        self._user_sessions: Dict[str, List[str]] = {}
        self._history_limit = max(1, settings.session_history_turn_limit) * 2

    def _is_expired(self, session: Dict[str, Any]) -> bool:
        expires_at = session.get("expires_at")
        return expires_at is not None and time.time() > expires_at

    def _cleanup_if_expired(self, session_id: str) -> None:
        session = self._store.get(session_id)
        if not session:
            return

        if self._is_expired(session):
            employee_code = session.get("employee_code")
            del self._store[session_id]

            if employee_code and employee_code in self._user_sessions:
                self._user_sessions[employee_code] = [
                    sid for sid in self._user_sessions[employee_code] if sid != session_id
                ]

    async def create_session(
        self,
        session_id: str,
        employee_code: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        now = time.time()
        expires_at = now + ttl_seconds if ttl_seconds else None

        self._store[session_id] = {
            "session_id": session_id,
            "employee_code": employee_code,
            "metadata": metadata or {},
            "history": [],
            "summary": None,
            "created_at": now,
            "last_updated": now,
            "expires_at": expires_at,
        }

        if employee_code:
            self._user_sessions.setdefault(employee_code, [])
            if session_id not in self._user_sessions[employee_code]:
                self._user_sessions[employee_code].append(session_id)

    async def session_exists(self, session_id: str) -> bool:
        self._cleanup_if_expired(session_id)
        return session_id in self._store

    async def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        self._cleanup_if_expired(session_id)
        return self._store.get(session_id)

    async def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        self._cleanup_if_expired(session_id)
        session = self._store.get(session_id)
        if not session:
            return

        session["history"].append(
            {
                "message_id": uuid4().hex,
                "role": role,
                "content": content,
                "metadata": metadata or {},
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        )

        if len(session["history"]) > self._history_limit:
            session["history"] = session["history"][-self._history_limit:]

        session["last_updated"] = time.time()

        if ttl_seconds:
            session["expires_at"] = time.time() + ttl_seconds

    async def get_conversation_history(
        self,
        session_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        self._cleanup_if_expired(session_id)
        session = self._store.get(session_id)
        if not session:
            return []

        history = session.get("history", [])
        return history[-(limit * 2):]

    async def map_user_to_session(
        self,
        employee_code: str,
        session_id: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        self._user_sessions.setdefault(employee_code, [])
        if session_id not in self._user_sessions[employee_code]:
            self._user_sessions[employee_code].append(session_id)

        if session_id in self._store and ttl_seconds:
            self._store[session_id]["expires_at"] = time.time() + ttl_seconds

    async def get_user_sessions(self, employee_code: str) -> List[str]:
        session_ids = self._user_sessions.get(employee_code, [])
        valid_session_ids: List[str] = []

        for session_id in session_ids:
            self._cleanup_if_expired(session_id)
            if session_id in self._store:
                valid_session_ids.append(session_id)

        self._user_sessions[employee_code] = valid_session_ids
        return valid_session_ids

    async def save_summary(
        self,
        session_id: str,
        summary: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        self._cleanup_if_expired(session_id)
        session = self._store.get(session_id)
        if not session:
            return

        session["summary"] = summary
        session["last_updated"] = time.time()

        if ttl_seconds:
            session["expires_at"] = time.time() + ttl_seconds

    async def get_summary(self, session_id: str) -> Optional[str]:
        self._cleanup_if_expired(session_id)
        session = self._store.get(session_id)
        if not session:
            return None
        return session.get("summary")

    async def touch_session(
        self,
        session_id: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        self._cleanup_if_expired(session_id)
        session = self._store.get(session_id)
        if not session:
            return

        session["last_updated"] = time.time()
        if ttl_seconds:
            session["expires_at"] = time.time() + ttl_seconds

    async def clear_session(self, session_id: str) -> None:
        session = self._store.get(session_id)
        if not session:
            return

        employee_code = session.get("employee_code")
        del self._store[session_id]

        if employee_code and employee_code in self._user_sessions:
            self._user_sessions[employee_code] = [
                sid for sid in self._user_sessions[employee_code] if sid != session_id
            ]
