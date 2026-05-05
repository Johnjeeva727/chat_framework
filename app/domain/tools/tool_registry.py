"""
Tool Registry - register your domain tools here.

Example:
    from app.domain.tools.tool_registry import tool_registry
    tool_registry.register("my_tool", my_tool_fn)
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Callable] = {}

    def register(self, name: str, fn: Callable) -> None:
        self._tools[name] = fn
        logger.info("[ToolRegistry] Registered tool: %s", name)

    async def invoke(self, name: str, params: Dict[str, Any]) -> Any:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' not registered.")
        return await self._tools[name](**params)

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())


tool_registry = ToolRegistry()
