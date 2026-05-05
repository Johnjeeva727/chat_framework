# app/domain/memory/context_manager.py placeholder
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional


class ContextManager(ABC):
    @abstractmethod
    async def get_user_memory(
        self,
        employee_code: str,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    async def set_user_memory(
        self,
        employee_code: str,
        key: str,
        value: Any,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def update_user_memory(
        self,
        employee_code: str,
        values: Dict[str, Any],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def delete_user_memory_key(
        self,
        employee_code: str,
        key: str,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def build_runtime_context(
        self,
        employee_code: Optional[str],
        session_id: Optional[str],
    ) -> Dict[str, Any]:
        raise NotImplementedError