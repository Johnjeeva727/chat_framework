from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


ToolResultStatus = Literal["success", "error", "partial", "no_result"]


def _normalize_payload(value: Any) -> Dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else {"value": dumped}
    if hasattr(value, "dict") and callable(value.dict):
        dumped = value.dict()
        return dumped if isinstance(dumped, dict) else {"value": dumped}
    return {"value": value}


class ToolExecutionResult(BaseModel):
    tool: str
    status: ToolResultStatus = "success"
    result: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_raw(cls, tool: str, value: Any) -> "ToolExecutionResult":
        result = _normalize_payload(value)
        error = result.get("error")

        if error:
            status: ToolResultStatus = "error"
        elif not result:
            status = "no_result"
        else:
            status = "success"

        metadata = {
            "result_keys": sorted(result.keys()),
            "has_citation": bool(result.get("_citation")),
        }

        return cls(
            tool=tool,
            status=status,
            result=result,
            error=str(error) if error else None,
            metadata=metadata,
        )
