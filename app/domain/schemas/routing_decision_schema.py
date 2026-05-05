from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


RoutingClass = Literal["live_personal_data", "policy_guidance", "hybrid", "true_generic", "out_of_scope"]


class RoutingDecision(BaseModel):
    original_intents: List[str] = Field(default_factory=list)
    original_sub_intents: Dict[str, List[str]] = Field(default_factory=dict)
    final_intents: List[str] = Field(default_factory=list)
    final_sub_intents: Dict[str, List[str]] = Field(default_factory=dict)
    routing_class: RoutingClass = "true_generic"
    override_reason: Optional[str] = None
    generic_avoided_reason: Optional[str] = None
    hybrid_reason: Optional[str] = None
    used_existing_nlu: bool = True