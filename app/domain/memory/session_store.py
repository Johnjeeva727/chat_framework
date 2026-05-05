from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class SessionStore(ABC):
    @abstractmethod
    async def create_session(
        self,
        session_id: str,
        employee_code: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def session_exists(self, session_id: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    async def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    async def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get_conversation_history(
        self,
        session_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    async def map_user_to_session(
        self,
        employee_code: str,
        session_id: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get_user_sessions(self, employee_code: str) -> List[str]:
        raise NotImplementedError

    @abstractmethod
    async def save_summary(
        self,
        session_id: str,
        summary: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get_summary(self, session_id: str) -> Optional[str]:
        raise NotImplementedError

    @abstractmethod
    async def touch_session(
        self,
        session_id: str,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def clear_session(self, session_id: str) -> None:
        raise NotImplementedError