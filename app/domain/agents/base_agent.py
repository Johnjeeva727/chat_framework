"""
BaseAgent - extend this to create your own domain agents.

Example:
    class MyAgent(BaseAgent):
        def __init__(self):
            super().__init__(name="My Agent", description="Does X")

        async def handle(self, state, tasks):
            for task in tasks:
                result = await tool_registry.invoke(task.lower(), {...})
                state.add_tool_result(task, result)
            return state
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from app.domain.langgraph.state import LangGraphState


class BaseAgent(ABC):
    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description

    @abstractmethod
    async def handle(
        self,
        state: LangGraphState,
        tasks: List[str]
    ) -> LangGraphState:
        """Execute tasks and update state with tool results."""
        raise NotImplementedError
