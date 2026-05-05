from typing import Optional, List
from pydantic import BaseModel, Field


class UserMemory(BaseModel):
    user_id: str
    employee_code: Optional[str] = None

    # Preferences
    preferred_language: Optional[str] = "en"
    preferred_response_style: Optional[str] = "concise"

    # Org context
    department: Optional[str] = None
    office_location: Optional[str] = None
    band: Optional[str] = None

    # Behavioral patterns
    frequent_intents: List[str] = Field(default_factory=list)
    frequent_domains: List[str] = Field(default_factory=list)

    # Metadata
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
