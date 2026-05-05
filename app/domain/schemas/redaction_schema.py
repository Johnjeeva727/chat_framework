from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field


class RedactionDecision(BaseModel):
    rule: str
    count: int = 0
    applied: bool = False


class RedactionResult(BaseModel):
    payload: Dict[str, Any] = Field(default_factory=dict)
    redacted: bool = False
    masked_fields: List[str] = Field(default_factory=list)
    decisions: List[RedactionDecision] = Field(default_factory=list)
