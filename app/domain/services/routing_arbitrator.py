from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

from app.domain.schemas.routing_decision_schema import RoutingDecision

logger = logging.getLogger(__name__)


class RoutingArbitrator:
    _SMALL_TALK_SIGNALS = (
        "hi",
        "hello",
        "hey",
        "how are you",
    )
    _POSSESSIVE_RE = re.compile(r"\b(my|mine)\b", re.IGNORECASE)
    _POLICY_PATTERNS = (
        re.compile(r"\b(policy|policies|rule|rules|guideline|guidelines|eligibility|eligible)\b", re.IGNORECASE),
        re.compile(r"\b(process|steps|procedure|manual|instructions|how to|how do i|how can i|apply|application)\b", re.IGNORECASE),
        re.compile(r"\b(reimbursement|allowance|deduction|carry forward|relocation|travel|meal card|holiday|bonus)\b", re.IGNORECASE),
    )
    _ENTERPRISE_PATTERNS = (
        re.compile(r"\b(payroll|payslip|leave|attendance|vpn|ticket|asset|access|claim|policy|wss|pcr|reimbursement|allowance|relocation|holiday|travel|benefit|fbp)\b", re.IGNORECASE),
    )
    _CLAIM_STATUS_RE = re.compile(r"\b(claim status|status of claim|track claim|check claim|reimbursement status)\b", re.IGNORECASE)
    _CLAIM_SUBMIT_RE = re.compile(r"\b(submit claim|submit reimbursement|file claim|raise claim|create claim|apply for reimbursement)\b", re.IGNORECASE)
    _CLAIM_INFO_RE = re.compile(
        r"\b(death claims?|claim)\b.*\b(doc\w*|certificate|certificates|required|requirement|requirements|eligibility|process|procedure|steps)\b"
        r"|\b(doc\w*|certificate|certificates|required|requirement|requirements|eligibility|process|procedure|steps)\b.*\b(death claims?|claim)\b",
        re.IGNORECASE,
    )
    _HR_TASK_PATTERNS = (
        ("LEAVE_BALANCE", re.compile(r"\b(leave balance|leave left|remaining leave|my leave)\b", re.IGNORECASE)),
        ("LEAVE_HISTORY", re.compile(r"\b(leave history|leave taken|leave transactions?|carry forward rules)\b", re.IGNORECASE)),
        ("ATTENDANCE_HISTORY", re.compile(r"\b(attendance history)\b", re.IGNORECASE)),
        ("ATTENDANCE_ANALYTICS", re.compile(r"\b(attendance|present|absent|late coming)\b", re.IGNORECASE)),
        ("PAYROLL", re.compile(r"\b(payroll|payslip|salary|bonus deduction|tax deduction|net pay)\b", re.IGNORECASE)),
        ("EMPLOYEE_DATA", re.compile(r"\b(employee data|profile|my details|my name|employee profile)\b", re.IGNORECASE)),
    )
    _IT_TASK_PATTERNS = (
        ("CHECK_VPN", re.compile(r"\b(vpn|vpn status)\b", re.IGNORECASE)),
        ("LIST_TICKETS", re.compile(r"\b(ticket status|my tickets|list tickets|ticket)\b", re.IGNORECASE)),
        ("CREATE_TICKET", re.compile(r"\b(create ticket|raise ticket|helpdesk ticket|laptop issue|system issue)\b", re.IGNORECASE)),
        ("REQUEST_ASSET", re.compile(r"\b(request asset|need laptop|need mouse|need monitor)\b", re.IGNORECASE)),
        ("ASSIGNED_ASSETS", re.compile(r"\b(assigned asset|my assets|allocated assets)\b", re.IGNORECASE)),
        ("REQUEST_ACCESS", re.compile(r"\b(request access|access request|application access)\b", re.IGNORECASE)),
    )

    def arbitrate(
        self,
        *,
        user_message: str,
        intents: List[str],
        sub_intents: Dict[str, List[str]],
        confidence: Optional[float] = None,
    ) -> RoutingDecision:
        normalized_intents = self._dedupe([intent for intent in intents if intent])
        normalized_sub_intents = {
            domain: self._dedupe(tasks or [])
            for domain, tasks in (sub_intents or {}).items()
            if domain
        }
        text = (user_message or "").strip()
        lowered = text.lower()

        # ── OUT_OF_SCOPE BYPASS ───────────────────────────────────────────────
        # If NLU classified as OUT_OF_SCOPE, respect it unconditionally.
        # Do NOT let enterprise/policy pattern matching override a refusal decision.
        if "OUT_OF_SCOPE" in normalized_intents:
            out_of_scope_tasks = normalized_sub_intents.get("OUT_OF_SCOPE", ["CANNOT_ANSWER"])
            logger.info(
                "routing_arbitration_out_of_scope_bypass",
                extra={
                    "user_message": text,
                    "out_of_scope_tasks": out_of_scope_tasks,
                },
            )
            return RoutingDecision(
                original_intents=normalized_intents,
                original_sub_intents=normalized_sub_intents,
                final_intents=["OUT_OF_SCOPE"],
                final_sub_intents={"OUT_OF_SCOPE": out_of_scope_tasks},
                routing_class="out_of_scope",
                override_reason="nlu_classified_as_out_of_scope",
                used_existing_nlu=True,
            )
        # ─────────────────────────────────────────────────────────────────────

        if self._is_small_talk_only(lowered, normalized_intents):
            return RoutingDecision(
                original_intents=normalized_intents,
                original_sub_intents=normalized_sub_intents,
                final_intents=normalized_intents or ["SMALL_TALK"],
                final_sub_intents=normalized_sub_intents or {"SMALL_TALK": ["GREETING"]},
                routing_class="true_generic",
                used_existing_nlu=True,
            )

        explicit_claim_submission = bool(self._CLAIM_SUBMIT_RE.search(text))
        claim_info_query = bool(self._CLAIM_INFO_RE.search(text))
        has_policy_signal = any(pattern.search(text) for pattern in self._POLICY_PATTERNS)
        has_enterprise_signal = any(pattern.search(text) for pattern in self._ENTERPRISE_PATTERNS)
        has_possessive = bool(self._POSSESSIVE_RE.search(text))
        claim_status_query = bool(self._CLAIM_STATUS_RE.search(text))

        if explicit_claim_submission and "POLICY" not in normalized_intents:
            has_policy_signal = False
        elif claim_info_query:
            has_policy_signal = True

        hr_task = self._match_hr_task(text)
        it_task = self._match_task(text, self._IT_TASK_PATTERNS)
        has_hr_live_signal = hr_task is not None or any(
            task != "SUBMIT_CLAIM" for task in normalized_sub_intents.get("HR", [])
        )
        has_it_live_signal = it_task is not None or "IT" in normalized_intents
        has_live_personal_signal = has_possessive and (has_hr_live_signal or has_it_live_signal)
        has_policy_domain = "POLICY" in normalized_intents
        generic_only = not normalized_intents or normalized_intents == ["GENERIC"]
        low_confidence = confidence is not None and confidence < 0.7

        final_intents = list(normalized_intents)
        final_sub_intents = dict(normalized_sub_intents)
        routing_class = "true_generic"
        override_reason = None
        generic_avoided_reason = None
        hybrid_reason = None
        used_existing_nlu = True

        if claim_status_query or claim_info_query:
            hr_tasks = [task for task in final_sub_intents.get("HR", []) if task != "SUBMIT_CLAIM"]
            if hr_tasks:
                final_sub_intents["HR"] = hr_tasks
            else:
                final_sub_intents.pop("HR", None)
                final_intents = [intent for intent in final_intents if intent != "HR"]

        if has_live_personal_signal and has_policy_signal:
            routing_class = "hybrid"
            hybrid_reason = "query_requests_live_personal_data_and_policy_guidance"
            final_intents = self._merge_domains(
                normalized_intents,
                self._domains_for_personal_signal(hr_task, it_task),
                ["POLICY"],
            )
            self._ensure_domain_task(final_sub_intents, "POLICY", "SEARCH_POLICY")
            self._ensure_personal_task(final_sub_intents, hr_task, it_task)
            override_reason = "hybrid_policy_plus_live_domain"
            used_existing_nlu = final_intents == normalized_intents

        elif has_policy_signal and not has_live_personal_signal:
            routing_class = "policy_guidance"
            if generic_only or "HR" in normalized_intents or "IT" in normalized_intents:
                final_intents = ["POLICY"]
                final_sub_intents = {"POLICY": ["SEARCH_POLICY"]}
                override_reason = (
                    "claim_status_without_supported_live_task_falls_back_to_policy_guidance"
                    if claim_status_query
                    else "claim_information_without_live_action_falls_back_to_policy_guidance"
                    if claim_info_query
                    else "policy_wording_overrides_tool_like_surface_terms"
                )
                used_existing_nlu = False
            else:
                final_intents = self._merge_domains(normalized_intents, ["POLICY"])
                self._ensure_domain_task(final_sub_intents, "POLICY", "SEARCH_POLICY")
            if generic_only or low_confidence:
                generic_avoided_reason = "enterprise_policy_guidance_detected"

        elif has_live_personal_signal:
            routing_class = "live_personal_data"
            personal_domains = self._domains_for_personal_signal(hr_task, it_task)
            if generic_only:
                final_intents = personal_domains or normalized_intents or ["GENERIC"]
                final_sub_intents = {}
                self._ensure_personal_task(final_sub_intents, hr_task, it_task)
                override_reason = "live_personal_signal_avoids_generic"
                generic_avoided_reason = "personal_enterprise_request_detected"
                used_existing_nlu = False
            else:
                final_intents = self._merge_domains(normalized_intents, personal_domains)
                self._ensure_personal_task(final_sub_intents, hr_task, it_task)

        elif generic_only and has_enterprise_signal:
            routing_class = "policy_guidance"
            final_intents = ["POLICY"]
            final_sub_intents = {"POLICY": ["SEARCH_POLICY"]}
            override_reason = "enterprise_like_query_avoids_generic"
            generic_avoided_reason = "enterprise_domain_signal_detected"
            used_existing_nlu = False

        elif has_policy_domain and (has_hr_live_signal or has_it_live_signal) and has_possessive:
            routing_class = "hybrid"
            hybrid_reason = "nlu_detected_policy_and_personal_domain_signals"
            self._ensure_domain_task(final_sub_intents, "POLICY", "SEARCH_POLICY")
            self._ensure_personal_task(final_sub_intents, hr_task, it_task)

        else:
            routing_class = "true_generic" if generic_only else "live_personal_data"

        if not final_intents:
            final_intents = ["GENERIC"]
        if not final_sub_intents:
            final_sub_intents = {final_intents[0]: ["GENERAL_QUERY"]}

        decision = RoutingDecision(
            original_intents=normalized_intents,
            original_sub_intents=normalized_sub_intents,
            final_intents=self._dedupe(final_intents),
            final_sub_intents={domain: self._dedupe(tasks) for domain, tasks in final_sub_intents.items()},
            routing_class=routing_class,
            override_reason=override_reason,
            generic_avoided_reason=generic_avoided_reason,
            hybrid_reason=hybrid_reason,
            used_existing_nlu=used_existing_nlu,
        )
        logger.info(
            "routing_arbitration_completed",
            extra={
                "intent": decision.final_intents,
                "sub_intent": decision.final_sub_intents,
                "routing_decision": decision.routing_class,
                "override_reason": decision.override_reason,
                "generic_avoided_reason": decision.generic_avoided_reason,
                "hybrid_reason": decision.hybrid_reason,
                "used_existing_nlu": decision.used_existing_nlu,
                "confidence_scores": {"nlu": confidence},
            },
        )
        return decision

    def _is_small_talk_only(self, lowered: str, intents: List[str]) -> bool:
        return intents == ["SMALL_TALK"] and any(signal in lowered for signal in self._SMALL_TALK_SIGNALS)

    def _domains_for_personal_signal(self, hr_task: Optional[str], it_task: Optional[str]) -> List[str]:
        domains: List[str] = []
        if hr_task:
            domains.append("HR")
        if it_task:
            domains.append("IT")
        return domains

    def _ensure_personal_task(
        self,
        sub_intents: Dict[str, List[str]],
        hr_task: Optional[str],
        it_task: Optional[str],
    ) -> None:
        if hr_task:
            self._ensure_domain_task(sub_intents, "HR", hr_task)
        if it_task:
            self._ensure_domain_task(sub_intents, "IT", it_task)

    def _ensure_domain_task(self, sub_intents: Dict[str, List[str]], domain: str, task: str) -> None:
        sub_intents.setdefault(domain, [])
        if task not in sub_intents[domain]:
            sub_intents[domain].append(task)

    def _match_hr_task(self, text: str) -> Optional[str]:
        if self._CLAIM_STATUS_RE.search(text) or self._CLAIM_INFO_RE.search(text):
            return None
        if self._CLAIM_SUBMIT_RE.search(text):
            return "SUBMIT_CLAIM"
        return self._match_task(text, self._HR_TASK_PATTERNS)

    def _match_task(self, text: str, candidates: tuple[tuple[str, re.Pattern[str]], ...]) -> Optional[str]:
        for task, pattern in candidates:
            if pattern.search(text):
                return task
        return None

    def _merge_domains(self, base: List[str], *extra_groups: List[str]) -> List[str]:
        merged = list(base)
        for group in extra_groups:
            for item in group:
                if item and item not in merged:
                    merged.append(item)
        return merged

    def _dedupe(self, values: List[str]) -> List[str]:
        seen: set[str] = set()
        ordered: List[str] = []
        for value in values:
            if not value or value in seen:
                continue
            seen.add(value)
            ordered.append(value)
        return ordered