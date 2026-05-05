# app/domain/memory/conversation_memory.py placeholder
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class ConversationMemory(ABC):
    @abstractmethod
    async def load_history(
        self,
        session_id: str,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    async def save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        metadata: Dict[str, Any] | None = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def summarize_history(
        self,
        session_id: str,
    ) -> Dict[str, Any]:
        raise NotImplementedError