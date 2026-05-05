from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel


MASK_TOKEN = "[REDACTED]"

# ✅ Keep regex definitions (but we won't use email/phone in global masking)
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\-\s().]{7,}\d)(?!\w)")

# ✅ FIXED (less aggressive)
EMPLOYEE_CODE_RE = re.compile(
    r"\bemp(?:loyee)?[-_ ]?(?:id|code)?[-_ ]?\d{3,}\b",
    re.IGNORECASE,
)

PAN_RE = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)

LABELED_ACCOUNT_RE = re.compile(
    r"(?i)\b(?:(?:bank\s+)?acc(?:ount)?(?:\s*(?:number|no|#))?|pan(?:\s*(?:number|no|#|acc(?:ount)?))?|ifsc(?:\s*(?:code))?)"
    r"(\s*[:=\-]?\s*)([A-Z0-9]{4,18})\b"
)


PARTIAL_EMPLOYEE_KEYWORDS = (
    "employee",
    "emp_id",
    "user_id",
    "userid",
)

# ❌ KEEP BUT WILL NOT USE
PARTIAL_EMAIL_KEYWORDS = (
    "email",
    "mail",
)

PARTIAL_PHONE_KEYWORDS = (
    "phone",
    "mobile",
)

PARTIAL_REFERENCE_KEYWORDS = (
    "ticket_id",
    "ticketid",
    "ticket",
    "asset_id",
    "assetid",
    "asset",
    "claim_id",
    "claimid",
    "claim",
    "access_id",
    "accessid",
)

FULL_REDACT_KEYWORDS = (
    "password",
    "token",
    "secret",
    "auth",
    "dob",
    "birth",
)

LAST_FOUR_VISIBLE_KEYWORDS = (
    "bank",
    "account",
    "aadhaar",
    "pan",
    "pf",
    "esi",
    "ifsc",
)

SAFE_IDENTIFIER_KEYS = {
    "request_id",
    "requestid",
    "session_id",
    "sessionid",
    "org_id",
    "orgid",
    "status",
    "status_code",
    "source_count",
    "count",
    "page",
}


def _normalize_key(key: str | None) -> str:
    if not key:
        return ""
    return key.replace("-", "_").replace(" ", "_").lower()


def _visible_mask(value: str, prefix: int, suffix: int) -> str:
    if not value:
        return value
    visible_boundary = prefix + suffix
    if len(value) <= visible_boundary:
        suffix = min(suffix, len(value))
        prefix = min(prefix, max(len(value) - suffix, 0))

    start = prefix
    end = max(len(value) - suffix, start)
    masked = []
    for index, char in enumerate(value):
        if start <= index < end and char.isalnum():
            masked.append("*")
        else:
            masked.append(char)
    return "".join(masked)


def _mask_all_characters(value: str) -> str:
    if not value:
        return value
    return "".join("*" if not char.isspace() else char for char in value)


def _mask_preserving_last_digits(value: str, visible_digits: int = 4) -> str:
    digit_positions = [index for index, char in enumerate(value) if char.isdigit()]
    if not digit_positions:
        return _mask_all_characters(value)

    visible_positions = set(digit_positions[-visible_digits:])
    masked = []
    for index, char in enumerate(value):
        if char.isdigit() and index not in visible_positions:
            masked.append("*")
        else:
            masked.append(char)
    return "".join(masked)


def _mask_preserving_last_alnum(value: str, visible_chars: int = 4) -> str:
    alnum_positions = [index for index, char in enumerate(value) if char.isalnum()]
    if not alnum_positions:
        return _mask_all_characters(value)

    visible_positions = set(alnum_positions[-visible_chars:])
    masked = []
    for index, char in enumerate(value):
        if char.isalnum() and index not in visible_positions:
            masked.append("*")
        else:
            masked.append(char)
    return "".join(masked)


def _mask_employee_value(value: str) -> str:
    compact = value.strip()
    if not compact:
        return value
    return _visible_mask(compact, prefix=3, suffix=2)


def _mask_reference_value(value: str) -> str:
    compact = value.strip()
    if not compact:
        return value
    return _visible_mask(compact, prefix=3, suffix=4)


def _mask_financial_value(value: str) -> str:
    compact = value.strip()
    if not compact:
        return value
    return _mask_preserving_last_alnum(compact, visible_chars=4)


def _mask_match_with(match: re.Match[str], masker) -> str:
    return masker(match.group(0))


# ✅ ✅ MAIN FIXED FUNCTION
def mask_sensitive_text(value: str) -> str:
    # ✅ Only financial + PAN masking

    masked = LABELED_ACCOUNT_RE.sub(
        lambda match: f"{match.group(0)[:-len(match.group(2))]}{_mask_financial_value(match.group(2))}",
        value,
    )

    masked = PAN_RE.sub(
        lambda match: _mask_match_with(match, _mask_financial_value),
        masked,
    )

    return masked


def is_sensitive_key(key: str | None) -> bool:
    normalized = _normalize_key(key)
    if not normalized:
        return False
    if normalized in SAFE_IDENTIFIER_KEYS:
        return False
    return any(
        keyword in normalized
        for keyword in (
            *PARTIAL_EMPLOYEE_KEYWORDS,
            *PARTIAL_REFERENCE_KEYWORDS,
            *FULL_REDACT_KEYWORDS,
            *LAST_FOUR_VISIBLE_KEYWORDS,
        )
    )


# ✅ FIXED (no email/phone masking)
def _mask_sensitive_string_by_key(value: str, key: str | None) -> str:
    normalized = _normalize_key(key)

    if any(keyword in normalized for keyword in FULL_REDACT_KEYWORDS):
        return _mask_all_characters(value)

    if any(keyword in normalized for keyword in LAST_FOUR_VISIBLE_KEYWORDS):
        return _mask_financial_value(value)

    if any(keyword in normalized for keyword in PARTIAL_REFERENCE_KEYWORDS):
        return _mask_reference_value(value)

    if any(keyword in normalized for keyword in PARTIAL_EMPLOYEE_KEYWORDS):
        return _mask_employee_value(value)

    return mask_sensitive_text(value)


def mask_sensitive_value(value: Any, key: str | None = None) -> Any:
    if value is None:
        return None

    if isinstance(value, BaseModel):
        return mask_sensitive_value(value.model_dump(), key=key)

    if hasattr(value, "model_dump") and callable(value.model_dump):
        return mask_sensitive_value(value.model_dump(), key=key)

    if isinstance(value, dict):
        return {
            str(item_key): mask_sensitive_value(item_value, key=str(item_key))
            for item_key, item_value in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [mask_sensitive_value(item, key=key) for item in value]

    if isinstance(value, str):
        if is_sensitive_key(key):
            return _mask_sensitive_string_by_key(value, key)
        return mask_sensitive_text(value)

    return value