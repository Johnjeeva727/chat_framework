from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ConversationMessage(BaseModel):
    message_id: Optional[str] = None
    role: str
    content: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    timestamp: Optional[str] = None


class RelatedConversation(BaseModel):
    session_id: str
    summary: Optional[str] = None


class FollowUpAnalysis(BaseModel):
    is_follow_up: bool = False
    reason: Optional[str] = None
    similarity_score: float = 0.0
    anchor_message: Optional[str] = None
    effective_query: str


class RuntimeConversationContext(BaseModel):
    history: List[ConversationMessage] = Field(default_factory=list)
    summary: Optional[str] = None
    related_conversations: List[RelatedConversation] = Field(default_factory=list)
    linked_session_ids: List[str] = Field(default_factory=list)
    follow_up: FollowUpAnalysis = Field(
        default_factory=lambda: FollowUpAnalysis(effective_query="")
    )
    tokens_used: int = 0
    truncated: bool = False
