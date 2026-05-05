from __future__ import annotations

import logging
import re
from typing import Any

from app.core.settings import get_settings

logger = logging.getLogger(__name__)

# AUDIT-FIX: expanded memory guardrails so salary/payroll content is filtered before persistence.
SENSITIVE_FIELD_PATTERNS = (
    "password",
    "token",
    "secret",
    "salary",
    "payroll",
    "ssn",
    "aadhaar",
    "pan",
    "dob",
    "phone",
    "mobile",
    "email",
    "address",
    "account",
)

_SENSITIVE_VALUE_PATTERNS = (
    re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b"),
    re.compile(r"\b\d{10,16}\b"),
)

_PII_BLOCKED_KEYS = {
    "salary",
    "bank_account",
    "pan_number",
    "passport",
    "aadhaar",
    "medical",
    "payslip",
    "net_pay",
    "tax",
    "ctc",
    "compensation",
}

_BANK_ACCOUNT_REGEX = re.compile(r"\b\d{9,18}\b")
_PAN_REGEX = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b", re.IGNORECASE)
_SALARY_REGEX = re.compile(
    r"\b(?:inr|usd|aed|rs\.?|₹|\$)\s?\d[\d,]*(?:\.\d+)?\b|\b\d[\d,]*(?:\.\d+)?\s?(?:inr|usd|aed|rupees?|salary|ctc|net\s*pay)\b",
    re.IGNORECASE,
)


class MemoryGuardrails:
    def __init__(self) -> None:
        self._settings = get_settings()

    def sanitize(self, value: Any, *, context: str) -> Any:
        if isinstance(value, dict):
            cleaned: dict[str, Any] = {}
            for key, item in value.items():
                if self._is_sensitive_key(key):
                    logger.info(
                        "memory_guardrail_key_skipped",
                        extra={"context": context, "key": key},
                    )
                    continue
                sanitized = self.sanitize(item, context=f"{context}.{key}")
                if sanitized in (None, "", [], {}):
                    continue
                cleaned[key] = sanitized
            return cleaned

        if isinstance(value, list):
            cleaned_list = [self.sanitize(item, context=context) for item in value]
            return [item for item in cleaned_list if item not in (None, "", [], {})]

        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if self._is_sensitive_value(text):
                logger.info(
                    "memory_guardrail_value_skipped",
                    extra={"context": context},
                )
                return None

            max_len = self._settings.memory_guardrail_max_value_length
            return text[:max_len]

        return value

    def is_pii_sensitive(self, key: str, value: str) -> bool:
        normalized_key = (key or "").strip().lower()
        text = (value or "").strip()
        if not text:
            return False

        if normalized_key in _PII_BLOCKED_KEYS:
            return True

        if _PAN_REGEX.search(text):
            return True
        if _BANK_ACCOUNT_REGEX.search(text):
            return True
        if _SALARY_REGEX.search(text):
            return True

        return False

    def _is_sensitive_key(self, key: str) -> bool:
        lowered = (key or "").strip().lower()
        return any(pattern in lowered for pattern in SENSITIVE_FIELD_PATTERNS)

    def _is_sensitive_value(self, value: str) -> bool:
        lowered = value.lower()
        if any(marker in lowered for marker in ("bearer ", "password", "secret", "token")):
            return True
        return any(pattern.search(value) for pattern in _SENSITIVE_VALUE_PATTERNS)
