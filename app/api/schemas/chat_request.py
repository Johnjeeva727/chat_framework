from pydantic import BaseModel, field_validator
from typing import Optional


class ChatRequest(BaseModel):
    message: str
    # A1: Removed hardcoded demo employee defaults. employee_code must come from JWT (A2).
    # Kept Optional here so the route can fall back to JWT emp_id gracefully.
    employee_code: Optional[str] = None
    answer_view: Optional[str] = None

    # ==============================
    # ✅ PHASE 7 ADDITION (SAFE)
    # ==============================
    session_id: Optional[str] = None

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str):
        if not value or not value.strip():
            raise ValueError("Message cannot be empty")
        return value.strip()

    @field_validator("employee_code")
    @classmethod
    def validate_employee_code(cls, value: Optional[str]):
        if value is not None and not value.strip():
            raise ValueError("employee_code cannot be empty if provided")
        return value.strip() if value else value

    @field_validator("answer_view")
    @classmethod
    def validate_answer_view(cls, value: Optional[str]):
        if value is None:
            return value
        normalized = value.strip().lower()
        if normalized not in {"concise", "detailed"}:
            raise ValueError("answer_view must be either 'concise' or 'detailed'")
        return normalized
