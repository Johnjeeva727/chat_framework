from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.domain.langgraph.state import LangGraphState
from app.domain.memory.memory_guardrails import MemoryGuardrails
from app.domain.memory.session_memory_schema import SessionMemory
from app.domain.memory.user_memory_schema import UserMemory

logger = logging.getLogger(__name__)

MAX_FREQUENT_ITEMS = 20


class MemoryExtractor:
    """
    Stateless post-turn memory extractor.

    Goals:
    - preserve existing memory values unless we have a better new value
    - support multi-intent session memory
    - keep backward compatibility with old single-intent fields
    - keep payloads small and JSON-safe
    """

    def __init__(self) -> None:
        self._guardrails = MemoryGuardrails()

    def extract_session(
        self,
        state: LangGraphState,
        existing: SessionMemory,
        final_response: Optional[str] = None,
    ) -> SessionMemory:
        updated = self._clone_session(existing)

        all_intents = self._extract_all_intents(state)
        all_sub_intents = self._extract_all_sub_intents(state)
        all_agents = self._extract_all_agents(state)

        primary_intent = all_intents[0] if all_intents else self._resolve_domain(state)
        primary_agent = all_agents[0] if all_agents else self._resolve_agent(state)
        primary_domain = primary_intent or self._resolve_domain(state)

        if primary_intent:
            updated.last_intent = primary_intent

        if primary_agent:
            updated.last_agent = primary_agent

        if primary_domain:
            updated.current_domain = primary_domain

        # New multi-intent fields if your SessionMemory schema has them
        if hasattr(updated, "last_intents"):
            setattr(updated, "last_intents", all_intents)

        if hasattr(updated, "last_sub_intents"):
            setattr(updated, "last_sub_intents", all_sub_intents)

        if hasattr(updated, "last_agents"):
            setattr(updated, "last_agents", all_agents)

        # Entities
        if getattr(state, "extracted_entities", None):
            sanitized_entities = self._guardrails.sanitize(
                self._safe_dict(state.extracted_entities),
                context="session.last_entities",
            )
            if isinstance(sanitized_entities, dict):
                filtered_entities: Dict[str, Any] = {}
                for key, value in sanitized_entities.items():
                    safe_value = self._safe_store_fact(
                        key=key,
                        value=value,
                        context="session.last_entities",
                    )
                    if safe_value is not None:
                        filtered_entities[key] = safe_value
                updated.last_entities = filtered_entities

        # Tool result
        if getattr(state, "tool_results", None):
            last_tool = state.tool_results[-1] if state.tool_results else None
            if last_tool:
                updated.last_tool_result = self._guardrails.sanitize(
                    self._safe_dict(last_tool),
                    context="session.last_tool_result",
                )

        # Retrieved docs / citations
        retrieved_docs = self._extract_retrieved_docs(state)
        if retrieved_docs:
            if hasattr(updated, "last_retrieved_document_refs"):
                setattr(
                    updated,
                    "last_retrieved_document_refs",
                    self._guardrails.sanitize(
                        retrieved_docs,
                        context="session.last_retrieved_document_refs",
                    ),
                )
            elif hasattr(updated, "last_retrieved_docs"):
                setattr(
                    updated,
                    "last_retrieved_docs",
                    self._guardrails.sanitize(
                        retrieved_docs,
                        context="session.last_retrieved_docs",
                    ),
                )

        # Final response
        response = final_response or getattr(state, "answer", None)
        if response:
            updated.last_response = self._guardrails.sanitize(
                response,
                context="session.last_response",
            )

        # Explicit last user message
        if getattr(state, "user_message", None):
            updated.last_user_message = self._guardrails.sanitize(
                state.user_message,
                context="session.last_user_message",
            )

        # Optional session summary retention
        if getattr(state, "session_summary", None) and hasattr(updated, "conversation_summary"):
            updated.conversation_summary = state.session_summary

        # Optional turn count increment
        if hasattr(updated, "turn_count"):
            current_turn_count = getattr(updated, "turn_count", 0) or 0
            setattr(updated, "turn_count", current_turn_count + 1)

        logger.debug(
            "[MemoryExtractor] session memory updated: "
            "primary_intent=%s all_intents=%s primary_agent=%s all_agents=%s domain=%s",
            updated.last_intent,
            all_intents,
            updated.last_agent,
            all_agents,
            updated.current_domain,
        )

        return updated

    def extract_user(
        self,
        state: LangGraphState,
        existing: UserMemory,
    ) -> UserMemory:
        updated = self._clone_user(existing)

        all_intents = self._extract_all_intents(state)
        all_domains = self._extract_all_domains(state)

        for intent in all_intents:
            updated.frequent_intents = _append_unique(
                updated.frequent_intents,
                intent,
                MAX_FREQUENT_ITEMS,
            )

        for domain in all_domains:
            updated.frequent_domains = _append_unique(
                updated.frequent_domains,
                domain,
                MAX_FREQUENT_ITEMS,
            )

        entities = getattr(state, "extracted_entities", None) or {}

        department = entities.get("department")
        if department and not getattr(updated, "department", None):
            safe_department = self._safe_store_fact(
                key="department",
                value=department,
                context="user.department",
            )
            if safe_department is not None:
                updated.department = safe_department

        office_location = entities.get("office_location") or entities.get("location")
        if office_location and not getattr(updated, "office_location", None):
            safe_location = self._safe_store_fact(
                key="office_location",
                value=office_location,
                context="user.office_location",
            )
            if safe_location is not None:
                updated.office_location = safe_location

        preferred_language = entities.get("preferred_language") or entities.get("language")
        if preferred_language and hasattr(updated, "preferred_language"):
            if not getattr(updated, "preferred_language", None):
                safe_language = self._safe_store_fact(
                    key="preferred_language",
                    value=preferred_language,
                    context="user.preferred_language",
                )
                if safe_language is not None:
                    updated.preferred_language = safe_language

        preferred_response_style = entities.get("preferred_response_style") or entities.get("response_style")
        if preferred_response_style and hasattr(updated, "preferred_response_style"):
            if not getattr(updated, "preferred_response_style", None):
                safe_response_style = self._safe_store_fact(
                    key="preferred_response_style",
                    value=preferred_response_style,
                    context="user.preferred_response_style",
                )
                if safe_response_style is not None:
                    updated.preferred_response_style = safe_response_style

        user_profile = getattr(state, "user_profile", None) or {}
        band = user_profile.get("band")
        if band and hasattr(updated, "band") and not getattr(updated, "band", None):
            safe_band = self._safe_store_fact(
                key="band",
                value=band,
                context="user.band",
            )
            if safe_band is not None:
                updated.band = safe_band

        logger.debug(
            "[MemoryExtractor] user memory updated: frequent_intents=%s frequent_domains=%s",
            updated.frequent_intents,
            updated.frequent_domains,
        )

        return updated

    # ------------------------------------------------------------------
    # Internal extraction helpers
    # ------------------------------------------------------------------

    def _extract_all_intents(self, state: LangGraphState) -> List[str]:
        intents: List[str] = []

        if getattr(state, "intents", None):
            for item in state.intents:
                if not item:
                    continue

                high_level = getattr(item, "high_level_intent", None)
                if high_level:
                    intents.append(high_level)

                nested = getattr(item, "intents", None) or []
                for nested_intent in nested:
                    if nested_intent:
                        intents.append(nested_intent)

        if getattr(state, "intent", None):
            high_level = getattr(state.intent, "high_level_intent", None)
            if high_level:
                intents.append(high_level)

            nested = getattr(state.intent, "intents", None) or []
            for nested_intent in nested:
                if nested_intent:
                    intents.append(nested_intent)

        if not intents:
            domain = self._resolve_domain(state)
            if domain:
                intents.append(domain)

        return _dedupe_preserve_order(intents)

    def _extract_all_sub_intents(self, state: LangGraphState) -> Dict[str, List[str]]:
        merged: Dict[str, List[str]] = {}

        if getattr(state, "intents", None):
            for item in state.intents:
                sub_map = getattr(item, "sub_intents", None) or {}
                self._merge_sub_intents(merged, sub_map)

        if getattr(state, "intent", None):
            sub_map = getattr(state.intent, "sub_intents", None) or {}
            self._merge_sub_intents(merged, sub_map)

        return {k: _dedupe_preserve_order(v) for k, v in merged.items() if v}

    def _extract_all_agents(self, state: LangGraphState) -> List[str]:
        agents: List[str] = []

        selected_agents = getattr(state, "selected_agents", None) or []
        routes = getattr(state, "routes", None) or []
        route_tasks = getattr(state, "route_tasks", None) or {}

        agents.extend([a for a in selected_agents if a])
        agents.extend([r for r in routes if r])

        for route_name in route_tasks.keys():
            if route_name:
                agents.append(route_name)

        return _dedupe_preserve_order(agents)

    def _extract_all_domains(self, state: LangGraphState) -> List[str]:
        domains = self._extract_all_intents(state)

        if not domains:
            domain = self._resolve_domain(state)
            if domain:
                domains.append(domain)

        return _dedupe_preserve_order(domains)

    def _resolve_agent(self, state: LangGraphState) -> Optional[str]:
        selected_agents = getattr(state, "selected_agents", None) or []
        if selected_agents:
            return selected_agents[0]

        routes = getattr(state, "routes", None) or []
        if routes:
            return routes[0]

        route_tasks = getattr(state, "route_tasks", None) or {}
        for route_name in route_tasks.keys():
            if route_name:
                return route_name

        return None

    def _resolve_domain(self, state: LangGraphState) -> Optional[str]:
        if getattr(state, "intent", None):
            high_level = getattr(state.intent, "high_level_intent", None)
            if high_level:
                return high_level

            nested = getattr(state.intent, "intents", None) or []
            if nested:
                return nested[0]

        if getattr(state, "intents", None):
            first = state.intents[0] if state.intents else None
            if first:
                high_level = getattr(first, "high_level_intent", None)
                if high_level:
                    return high_level

                nested = getattr(first, "intents", None) or []
                if nested:
                    return nested[0]

        route_tasks = getattr(state, "route_tasks", None) or {}
        for route_name in route_tasks.keys():
            mapped = self._route_to_domain(route_name)
            if mapped:
                return mapped

        return None

    def _extract_retrieved_docs(self, state: LangGraphState) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []

        for citation in getattr(state, "citations", None) or []:
            if isinstance(citation, dict):
                docs.append(self._safe_dict(citation))
            elif hasattr(citation, "model_dump"):
                try:
                    docs.append(self._safe_dict(citation.model_dump()))
                except Exception:
                    docs.append({"value": str(citation)})
            else:
                docs.append({"value": str(citation)})

        return docs

    def _merge_sub_intents(
        self,
        target: Dict[str, List[str]],
        source: Dict[str, List[str]],
    ) -> None:
        for domain, sub_list in (source or {}).items():
            if not domain:
                continue
            if domain not in target:
                target[domain] = []
            for sub in sub_list or []:
                if sub:
                    target[domain].append(sub)

    def _route_to_domain(self, route_name: str) -> Optional[str]:
        if not route_name:
            return None
        if route_name == "small_talk_node":
            return "SMALL_TALK"
        if route_name.endswith("_node"):
            return route_name[:-5].upper()
        return route_name.upper()

    def _safe_dict(self, value: Any) -> Dict[str, Any]:
        if isinstance(value, dict):
            return value

        if hasattr(value, "model_dump"):
            try:
                dumped = value.model_dump()
                return dumped if isinstance(dumped, dict) else {"value": dumped}
            except Exception:
                return {"value": str(value)}

        if hasattr(value, "dict"):
            try:
                dumped = value.dict()
                return dumped if isinstance(dumped, dict) else {"value": dumped}
            except Exception:
                return {"value": str(value)}

        return {"value": str(value)}

    def _clone_session(self, existing: SessionMemory) -> SessionMemory:
        if hasattr(existing, "model_copy"):
            return existing.model_copy(deep=True)
        return existing.copy(deep=True)

    def _clone_user(self, existing: UserMemory) -> UserMemory:
        if hasattr(existing, "model_copy"):
            return existing.model_copy(deep=True)
        return existing.copy(deep=True)

    def _safe_store_fact(self, key: str, value: Any, context: str) -> Any:
        text_value = str(value or "").strip()
        if self._guardrails.is_pii_sensitive(key, text_value):
            logger.warning(
                "memory_pii_fact_blocked",
                extra={"context": context, "key": key},
            )
            return None
        return self._guardrails.sanitize(value, context=context)


def _append_unique(items: List[str], value: str, max_items: int) -> List[str]:
    if not value:
        return items

    updated = list(items or [])
    if value in updated:
        updated.remove(value)
    updated.append(value)

    if len(updated) > max_items:
        updated = updated[-max_items:]

    return updated


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen = set()
    output: List[str] = []

    for item in items or []:
        if not item:
            continue
        if item in seen:
            continue
        seen.add(item)
        output.append(item)

    return output
