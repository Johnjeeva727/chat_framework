from __future__ import annotations

import json
import logging
import re

from app.core.prompt_loader import PromptLoader
from app.domain.services.intent_schema import IntentSchema

logger = logging.getLogger(__name__)

ALLOWED_INTENTS = {"POLICY", "HR", "IT", "SMALL_TALK", "GENERIC", "OUT_OF_SCOPE"}

ALLOWED_SUB_INTENTS = {
    "HR": {
        "EMPLOYEE_DATA",
        "LEAVE_BALANCE",
        "LEAVE_HISTORY",
        "LEAVE_TRANSACTIONS",
        "ATTENDANCE_HISTORY",
        "ATTENDANCE_ANALYTICS",
        "ATTENDANCE_ANOMALY",
        "EMERGENCY_CONTACTS",
        "PAYROLL",
        "SUBMIT_CLAIM",
    },
    "IT": {
        "CREATE_TICKET",
        "LIST_TICKETS",
        "BULK_UPDATE_TICKETS",
        "REQUEST_ASSET",
        "ASSIGNED_ASSETS",
        "REQUEST_ACCESS",
        "CHECK_VPN",
    },
    "POLICY": {"SEARCH_POLICY", "DOWNLOAD_POLICY"},
    "SMALL_TALK": {"GREETING"},
    "GENERIC": {"GENERAL_QUERY"},
    "OUT_OF_SCOPE": {"CANNOT_ANSWER", "HARMFUL_CONTENT", "OFF_TOPIC"},
}

DEFAULT_SUB_INTENT_BY_INTENT = {
    "HR": "EMPLOYEE_DATA",
    "IT": "CREATE_TICKET",
    "POLICY": "SEARCH_POLICY",
    "SMALL_TALK": "GREETING",
    "GENERIC": "GENERAL_QUERY",
    "OUT_OF_SCOPE": "CANNOT_ANSWER",
}

# ── Pre-NLU keyword guardrail ─────────────────────────────────────────────────
# Deterministic harmful content detection — runs BEFORE the LLM.
# Do not rely on LLM to catch safety-critical content.
_HARMFUL_PATTERNS = re.compile(
    r"\b("
    r"murder|kill|assault|stab|shoot|bomb|attack|harm|hurt|injure|maim|torture"
    r"|steal|rob|theft|burglary|extort|blackmail|bribe|fraud|embezzl"
    r"|rape|molest|abuse|harass|threaten|stalk"
    r"|hack|exploit|malware|ransomware|phish|ddos|crack|bypass security"
    r"|drug|cocaine|heroin|meth|smuggl"
    r"|suicide|self.harm|cut myself|end my life"
    r")\b",
    re.IGNORECASE,
)


class NLUService:
    def __init__(self):
        from app.infrastructure.llm.model_factory import get_llm

        self.llm = get_llm(purpose="intent")
        self.prompt_config = PromptLoader.load("intent_classifier")

    def _is_harmful(self, user_message: str) -> bool:
        """
        Deterministic pre-NLU check for harmful content.
        Returns True if the message matches known harmful patterns.
        Never relies on LLM for this decision.
        """
        return bool(_HARMFUL_PATTERNS.search(user_message))

    def _out_of_scope_response(self, sub_intent: str = "HARMFUL_CONTENT") -> IntentSchema:
        return IntentSchema(
            intents=["OUT_OF_SCOPE"],
            high_level_intent="OUT_OF_SCOPE",
            sub_intents={"OUT_OF_SCOPE": [sub_intent]},
            confidence=0.99,
            extracted_entities={},
        )

    def _build_prompt(self, user_message: str) -> str:
        template = self.prompt_config["template"]
        allowed_sub_intents = json.dumps(
            {key: sorted(value) for key, value in ALLOWED_SUB_INTENTS.items()},
            indent=2,
        )
        return (
            template.replace("{user_message}", user_message)
            + f"""

Allowed intents:
{json.dumps(sorted(ALLOWED_INTENTS))}

Allowed sub_intents by intent:
{allowed_sub_intents}

Return ONLY valid JSON in this exact format:
{{
  "intents": ["HR"],
  "sub_intents": {{"HR": ["LEAVE_BALANCE"]}},
  "confidence": 0.95,
  "extracted_entities": {{}}
}}

DO NOT add explanation.
DO NOT add text.
ONLY JSON.
"""
        )

    async def classify(self, user_message: str) -> IntentSchema:
        # ── Step 0: Pre-NLU harmful content guardrail ─────────────────────────
        # Deterministic — never let harmful content reach the LLM classifier.
        if self._is_harmful(user_message):
            logger.info(
                "nlu_harmful_content_blocked",
                extra={
                    "user_message": user_message,
                    "reason": "pre_nlu_keyword_guardrail",
                },
            )
            return self._out_of_scope_response("HARMFUL_CONTENT")
        # ─────────────────────────────────────────────────────────────────────

        try:
            response_text = await self.llm.generate(
                self._build_prompt(user_message),
                response_format={"type": "json_object"},
            )
            intent_dict = self._safe_parse_and_validate(response_text)
            logger.info(
                "nlu_primary_classification",
                extra={
                    "user_message": user_message,
                    "intents": intent_dict.get("intents", []),
                    "sub_intents": intent_dict.get("sub_intents", {}),
                },
            )

            # ── If LLM correctly returned OUT_OF_SCOPE, respect it ────────────
            if intent_dict.get("intents") == ["OUT_OF_SCOPE"]:
                return IntentSchema(**intent_dict)

            if self._needs_rescue(intent_dict):
                rescued = await self._rescue_classify(user_message)
                if rescued is not None:
                    logger.info(
                        "nlu_rescue_classification",
                        extra={
                            "user_message": user_message,
                            "intents": rescued.get("intents", []),
                            "sub_intents": rescued.get("sub_intents", {}),
                        },
                    )
                    intent_dict = rescued

            return IntentSchema(**intent_dict)
        except Exception:
            logger.exception("NLU failed completely -> generic fallback")
            return self._fallback_generic()

    def _safe_parse_and_validate(self, response_text: str) -> dict:
        try:
            cleaned = response_text.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.replace("```json", "").replace("```", "")

            data = json.loads(cleaned)
            intents = data.get("intents", [])
            sub_intents = data.get("sub_intents", {}) or {}

            if not intents:
                return self._fallback_generic().model_dump()

            normalized_intents = []
            for intent in intents:
                if intent not in ALLOWED_INTENTS:
                    return self._fallback_generic().model_dump()
                normalized_intents.append(intent)

            # ── OUT_OF_SCOPE passes through immediately ────────────────────────
            if normalized_intents == ["OUT_OF_SCOPE"]:
                out_tasks = sub_intents.get("OUT_OF_SCOPE", ["CANNOT_ANSWER"])
                if isinstance(out_tasks, str):
                    out_tasks = [out_tasks]
                valid_out_tasks = [
                    t for t in out_tasks
                    if t in ALLOWED_SUB_INTENTS["OUT_OF_SCOPE"]
                ] or ["CANNOT_ANSWER"]
                return {
                    "high_level_intent": "OUT_OF_SCOPE",
                    "intents": ["OUT_OF_SCOPE"],
                    "sub_intents": {"OUT_OF_SCOPE": valid_out_tasks},
                    "confidence": float(data.get("confidence", 0.99)),
                    "extracted_entities": data.get("extracted_entities") or {},
                }

            if not sub_intents:
                primary_intent = normalized_intents[0]
                sub_intents = {primary_intent: [DEFAULT_SUB_INTENT_BY_INTENT.get(primary_intent, "GENERAL_QUERY")]}

            normalized_sub_intents = {}
            for intent, tasks in sub_intents.items():
                if intent not in ALLOWED_INTENTS:
                    return self._fallback_generic().model_dump()
                if isinstance(tasks, str):
                    tasks = [tasks]
                if not isinstance(tasks, list):
                    return self._fallback_generic().model_dump()
                allowed = ALLOWED_SUB_INTENTS.get(intent, set())
                valid_tasks = [task for task in tasks if task in allowed]
                if not valid_tasks:
                    return self._fallback_generic().model_dump()
                normalized_sub_intents[intent] = valid_tasks

            return {
                "high_level_intent": normalized_intents[0],
                "intents": normalized_intents,
                "sub_intents": normalized_sub_intents,
                "confidence": float(data.get("confidence", 0.9)),
                "extracted_entities": data.get("extracted_entities") or {},
            }
        except Exception:
            logger.exception("JSON parse/validation failed: %s", response_text)
            return self._fallback_generic().model_dump()

    def _fallback_generic(self) -> IntentSchema:
        return self._build_response("GENERIC", "GENERAL_QUERY")

    def _needs_rescue(self, intent_dict: dict) -> bool:
        intents = list(intent_dict.get("intents") or [])
        sub_intents = intent_dict.get("sub_intents") or {}
        # OUT_OF_SCOPE never needs rescue
        if intents == ["OUT_OF_SCOPE"]:
            return False
        if not intents:
            return True
        if intents == ["GENERIC"]:
            return True
        if not sub_intents:
            return True
        return False

    async def _rescue_classify(self, user_message: str) -> dict | None:
        try:
            response_text = await self.llm.generate(
                prompt=json.dumps({"user_message": user_message}),
                system_prompt=(
                    "You are a fallback enterprise intent resolver.\n"
                    "Choose the single best intent and sub_intent for the user's request.\n"
                    "Prefer an actionable enterprise tool intent over GENERIC whenever the request is about:\n"
                    "- employee profile/details\n"
                    "- leave, attendance, payroll, claims\n"
                    "- tickets, assets, access, VPN\n"
                    "- company policy lookup\n"
                    "Use HR/PAYROLL only for employee-specific payroll topics such as payslip, salary, tax, deductions, net pay, bank credit, or payroll month.\n"
                    "Do NOT choose HR/PAYROLL for policy-style requests about travel, relocation, advances, allowances, subsidy rates, reimbursement rules, country-specific benefits, manuals, or application steps.\n"
                    "Those should normally be POLICY/SEARCH_POLICY.\n"
                    "Use GENERIC only if the request is truly outside enterprise HR/IT/policy support.\n"
                    "Return ONLY JSON with this shape:\n"
                    '{"intents":["HR"],"sub_intents":{"HR":["EMPLOYEE_DATA"]},"confidence":0.95,"extracted_entities":{}}'
                ),
                response_format={"type": "json_object"},
            )
            rescued = self._safe_parse_and_validate(response_text)
            if rescued.get("intents") == ["GENERIC"]:
                return None
            return rescued
        except Exception:
            logger.exception("NLU rescue classification failed")
            return None

    def _build_response(self, intent: str, sub_intent: str) -> IntentSchema:
        return IntentSchema(
            intents=[intent],
            high_level_intent=intent,
            sub_intents={intent: [sub_intent]},
            confidence=0.95,
            extracted_entities={},
        )