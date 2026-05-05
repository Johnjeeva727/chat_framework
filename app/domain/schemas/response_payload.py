from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from app.domain.schemas.citation_schema import Citation


class ResponseCard(BaseModel):
    type: str
    title: str
    data: Dict[str, Any] = Field(default_factory=dict)


class StructuredResponsePayload(BaseModel):
    response_type: str = "text"
    summary: Optional[str] = None
    cards: List[ResponseCard] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    follow_up_options: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)