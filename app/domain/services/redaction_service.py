from __future__ import annotations

import copy
from typing import Any, Dict, Iterable

from app.core.masking import EMAIL_RE, EMPLOYEE_CODE_RE, PHONE_RE, mask_sensitive_text, mask_sensitive_value
from app.domain.schemas.redaction_schema import RedactionDecision, RedactionResult


class RedactionService:
    _TEXT_FIELDS = (
        "response",
        "response_text",
        "answer",
        "error",
        "message",
        "snippet",
        "content",
        "summary",
        "user_message",
    )
    _RECURSIVE_FIELDS = (
        "structured_payload",
        "sources",
        "citations",
        "debug",
        "follow_up_options",
    )
    _OUTPUT_TEXT_FIELDS = {
        "response",
        "response_text",
        "answer",
        "snippet",
        "content",
        "summary",
    }

    def redact_payload(self, payload: Dict[str, Any]) -> RedactionResult:
        working = copy.deepcopy(payload)
        masked_fields: list[str] = []
        exempt_text_fields, exempt_recursive_fields = self._exemptions_for_payload(working)
        decision_payload = self._payload_for_decisions(
            working,
            exempt_text_fields=exempt_text_fields,
            exempt_recursive_fields=exempt_recursive_fields,
        )

        decisions = [
            self._decision("employee_identifier", decision_payload, (EMPLOYEE_CODE_RE,)),
            self._decision("email", decision_payload, (EMAIL_RE,)),
            self._decision("phone", decision_payload, (PHONE_RE,)),
        ]

        for field in self._TEXT_FIELDS:
            if field in exempt_text_fields:
                continue
            if isinstance(working.get(field), str):
                redacted_text = mask_sensitive_text(working[field])
                if redacted_text != working[field]:
                    working[field] = redacted_text
                    masked_fields.append(field)

        for field in self._RECURSIVE_FIELDS:
            if field in exempt_recursive_fields:
                continue
            if field in working and working[field] is not None:
                redacted_value = mask_sensitive_value(working[field], key=field)
                if redacted_value != working[field]:
                    working[field] = redacted_value
                    masked_fields.append(field)

        redacted = any(decision.applied for decision in decisions) or bool(masked_fields)
        return RedactionResult(
            payload=working,
            redacted=redacted,
            masked_fields=sorted(set(masked_fields)),
            decisions=decisions,
        )

    def _decision(
        self,
        rule: str,
        payload: Dict[str, Any],
        patterns: Iterable[Any],
    ) -> RedactionDecision:
        haystack = self._flatten_text(payload)
        count = 0
        for pattern in patterns:
            count += len(pattern.findall(haystack))
        return RedactionDecision(rule=rule, count=count, applied=count > 0)

    def _flatten_text(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, dict):
            return " ".join(self._flatten_text(item) for item in value.values())
        if isinstance(value, (list, tuple, set)):
            return " ".join(self._flatten_text(item) for item in value)
        return str(value)

    def _exemptions_for_payload(self, payload: Dict[str, Any]) -> tuple[set[str], set[str]]:
        exempt_text_fields: set[str] = set()
        exempt_recursive_fields: set[str] = set()

        if self._is_policy_payload(payload) or self._is_emergency_contacts_payload(payload):
            exempt_text_fields.update(self._OUTPUT_TEXT_FIELDS)
            exempt_recursive_fields.update({"structured_payload", "sources", "citations", "follow_up_options"})

        return exempt_text_fields, exempt_recursive_fields

    def _payload_for_decisions(
        self,
        payload: Dict[str, Any],
        *,
        exempt_text_fields: set[str],
        exempt_recursive_fields: set[str],
    ) -> Dict[str, Any]:
        decision_payload = copy.deepcopy(payload)
        for field in exempt_text_fields | exempt_recursive_fields:
            decision_payload.pop(field, None)
        return decision_payload

    def _is_policy_payload(self, payload: Dict[str, Any]) -> bool:
        domain = str(payload.get("domain") or "").upper()
        if domain == "POLICY":
            return True
        detected_intent = payload.get("detected_intent")
        if self._contains_policy_marker(detected_intent):
            return True
        debug = payload.get("debug")
        if isinstance(debug, dict):
            if self._contains_policy_marker(debug.get("intents")):
                return True
            if self._contains_policy_marker(debug.get("routes")):
                return True
        structured_payload = payload.get("structured_payload")
        if isinstance(structured_payload, dict):
            if str(structured_payload.get("type") or "").lower() == "policy_response":
                return True
            for table in structured_payload.get("tables") or []:
                if isinstance(table, dict) and str(table.get("table_type") or "").lower() == "policy_data_table":
                    return True
        if any(self._contains_document_citation(item) for item in (payload.get("sources") or [])):
            return True
        if any(self._contains_document_citation(item) for item in (payload.get("citations") or [])):
            return True
        return False

    def _is_emergency_contacts_payload(self, payload: Dict[str, Any]) -> bool:
        structured_payload = payload.get("structured_payload")
        if (
            isinstance(structured_payload, dict)
            and "contacts" in structured_payload
            and "count" in structured_payload
        ):
            return True

        return any(self._contains_emergency_contact_marker(item) for item in (payload.get("sources") or []))

    def _contains_emergency_contact_marker(self, value: Any) -> bool:
        if isinstance(value, str):
            lowered = value.lower()
            return "emergency_contacts" in lowered or "getemergencycontacts" in lowered
        if isinstance(value, dict):
            return any(self._contains_emergency_contact_marker(item) for item in value.values())
        if isinstance(value, (list, tuple, set)):
            return any(self._contains_emergency_contact_marker(item) for item in value)
        return False

    def _contains_policy_marker(self, value: Any) -> bool:
        if isinstance(value, str):
            lowered = value.strip().lower()
            return lowered == "policy" or "policy" in lowered
        if isinstance(value, dict):
            return any(self._contains_policy_marker(item) for item in value.values())
        if isinstance(value, (list, tuple, set)):
            return any(self._contains_policy_marker(item) for item in value)
        return False

    def _contains_document_citation(self, value: Any) -> bool:
        if isinstance(value, dict):
            document_name = str(value.get("document_name") or "").strip()
            source_type = str(value.get("source_type") or "").strip().lower()
            api_name = str(value.get("api_name") or "").strip()
            if document_name and (source_type in {"document", "policy_document", "blob", "uploaded_document", ""}) and not api_name:
                return True
            return any(self._contains_document_citation(item) for item in value.values())
        if isinstance(value, (list, tuple, set)):
            return any(self._contains_document_citation(item) for item in value)
        return False
