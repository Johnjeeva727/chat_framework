from abc import ABC, abstractmethod
from typing import Dict, Any


class BaseTool(ABC):
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    @abstractmethod
    async def execute(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """
        Each tool must implement this method.
        It should return structured data (NOT natural language).
        """
        raise NotImplementedError

    # ==============================
    # OPTIONAL: COMMON VALIDATION
    # ==============================
    def validate_required(self, parameters: Dict[str, Any], required_fields: list):
        for field in required_fields:
            if field not in parameters or parameters[field] is None:
                raise ValueError(f"{field} is required")