from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.domain.schemas.citation_schema import Citation


AgentStatus = Literal["success", "partial", "error", "no_result"]


class AgentResult(BaseModel):
    """
    Standard internal result envelope for every agent node / tool-backed node.

    Target schema:
    - status
    - intent
    - answer_text
    - structured_data
    - tool_calls
    - citations
    - warnings
    - error
    - next_actions

    Compatibility fields kept:
    - agent_name
    """

    agent_name: str
    status: AgentStatus = "success"
    intent: Optional[str] = None
    answer_text: str = ""
    structured_data: Dict[str, Any] = Field(default_factory=dict)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    error: Optional[str] = None
    next_actions: List[str] = Field(default_factory=list)

    # Backward-compatible aliases used by older code paths.
    metadata: Dict[str, Any] = Field(default_factory=dict)
    errors: List[str] = Field(default_factory=list)

    @property
    def message(self) -> str:
        return self.answer_text

    @property
    def data(self) -> Dict[str, Any]:
        return self.structured_data

    @classmethod
    def from_text(
        cls,
        agent_name: str,
        message: str,
        intent: Optional[str] = None,
        status: AgentStatus = "success",
        warnings: Optional[List[str]] = None,
        next_actions: Optional[List[str]] = None,
    ) -> "AgentResult":
        return cls(
            agent_name=agent_name,
            intent=intent,
            status=status,
            answer_text=message,
            warnings=warnings or [],
            next_actions=next_actions or [],
        )

    @classmethod
    def from_error(
        cls,
        agent_name: str,
        error: str,
        intent: Optional[str] = None,
        answer_text: str = "",
        warnings: Optional[List[str]] = None,
        next_actions: Optional[List[str]] = None,
    ) -> "AgentResult":
        return cls(
            agent_name=agent_name,
            intent=intent,
            status="error",
            answer_text=answer_text,
            error=error,
            warnings=warnings or [],
            next_actions=next_actions or [],
            errors=[error],
        )

    def model_dump(self, *args, **kwargs):
        payload = super().model_dump(*args, **kwargs)
        # Keep legacy mirrors present in serialized output while migrating callers.
        payload.setdefault("message", self.answer_text)
        payload.setdefault("data", self.structured_data)
        return payload