from pydantic import BaseModel, Field, validator
from typing import Dict, List, Optional


class IntentSchema(BaseModel):
    """
    Structured output from NLU classifier.
    Ensures consistent and safe intent representation.
    """

    high_level_intent: Optional[str] = Field(
        default=None,
        description="Primary intent"
    )

    intents: List[str] = Field(
        default_factory=list,
        description="Detected intents"
    )

    sub_intents: Dict[str, List[str]] = Field(
        default_factory=dict,
        description="Domain → sub-intents mapping"
    )

    confidence: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description="Confidence score"
    )

    extracted_entities: Dict = Field(
        default_factory=dict,
        description="Extracted entities"
    )

    # ==============================
    # VALIDATIONS (IMPORTANT)
    # ==============================

    @validator("intents", pre=True, always=True)
    def ensure_intents_not_empty(cls, v):
        if not v:
            return ["GENERIC"]
        return v

    @validator("sub_intents", pre=True, always=True)
    def ensure_sub_intents_not_empty(cls, v, values):
        if not v:
            intents = values.get("intents", ["GENERIC"])
            return {intents[0]: ["GENERAL_QUERY"]}
        return v

    @validator("high_level_intent", pre=True, always=True)
    def ensure_high_level_intent(cls, v, values):
        if not v:
            intents = values.get("intents", ["GENERIC"])
            return intents[0]
        return v