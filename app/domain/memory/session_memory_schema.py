from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SessionMemory(BaseModel):
    # Required by memory_manager.py
    session_id: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None

    # Legacy / compatibility fields
    last_response: Optional[str] = None
    last_user_message: Optional[str] = None
    last_agent: Optional[str] = None
    last_intent: Optional[str] = None
    current_domain: Optional[str] = None

    # New standardized session memory fields
    last_entities: Dict[str, Any] = Field(default_factory=dict)
    last_tool_result: Dict[str, Any] = Field(default_factory=dict)
    last_retrieved_document_refs: List[Dict[str, Any]] = Field(default_factory=list)

    # Multi-intent support
    last_intents: List[str] = Field(default_factory=list)
    last_sub_intents: Dict[str, List[str]] = Field(default_factory=dict)
    last_agents: List[str] = Field(default_factory=list)

    # Optional summary/meta
    conversation_summary: Optional[str] = None
    turn_count: int = 0

    def merge_legacy_fields(self) -> None:
        if self.last_intents and not self.last_intent:
            self.last_intent = self.last_intents[0]

        if self.last_agents and not self.last_agent:
            self.last_agent = self.last_agents[0]

        if self.current_domain is None and self.last_intents:
            self.current_domain = self.last_intents[0]

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "SessionMemory":
        if not data:
            return cls()

        memory = cls(**data)
        memory.merge_legacy_fields()
        return memory

    def to_dict(self) -> Dict[str, Any]:
        self.merge_legacy_fields()
        return self.model_dump()