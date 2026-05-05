from __future__ import annotations
 
from typing import Any, Dict, List, Optional
 
from pydantic import BaseModel, Field

from app.domain.schemas.citation_schema import Citation
from app.domain.schemas.response_payload import StructuredResponsePayload
from app.domain.schemas.tool_result_schema import ToolExecutionResult
 

_TOOL_CITATION_DEFAULTS: Dict[str, Dict[str, str]] = {}


def _sanitize_for_json(value: Any, seen: Optional[set[int]] = None) -> Any:
    """
    Removes circular references and converts unknown objects into safe JSON values.
    """
    if seen is None:
        seen = set()
 
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
 
    obj_id = id(value)
    if obj_id in seen:
        return "<circular_reference_removed>"
 
    if isinstance(value, dict):
        seen.add(obj_id)
        sanitized = {}
        for k, v in value.items():
            sanitized[str(k)] = _sanitize_for_json(v, seen)
        seen.remove(obj_id)
        return sanitized
 
    if isinstance(value, (list, tuple, set)):
        seen.add(obj_id)
        sanitized = [_sanitize_for_json(v, seen) for v in value]
        seen.remove(obj_id)
        return sanitized
 
    if hasattr(value, "model_dump"):
        try:
            return _sanitize_for_json(value.model_dump(), seen)
        except Exception:
            return str(value)
 
    if hasattr(value, "dict"):
        try:
            return _sanitize_for_json(value.dict(), seen)
        except Exception:
            return str(value)
 
    if hasattr(value, "__dict__"):
        return str(value)
 
    return str(value)
 
 
def _extract_detected_intent(state) -> Any:
    intents: List[str] = []
 
    if getattr(state, "intents", None):
        for item in state.intents:
            if item and getattr(item, "high_level_intent", None):
                intents.append(item.high_level_intent)
 
    if not intents and getattr(state, "intent", None):
        if getattr(state.intent, "intents", None):
            intents = [i for i in state.intent.intents if i]
        elif getattr(state.intent, "high_level_intent", None):
            intents = [state.intent.high_level_intent]
 
    deduped: List[str] = []
    seen = set()
    for intent in intents:
        if intent and intent not in seen:
            deduped.append(intent)
            seen.add(intent)
 
    if not deduped:
        return None
    if len(deduped) == 1:
        return deduped[0]
    return deduped
 
 
class ChatDebugInfo(BaseModel):
    request_id: Optional[str] = None
    intents: List[str] = Field(default_factory=list)
    sub_intents: Dict[str, List[str]] = Field(default_factory=dict)
    confidence: Optional[float] = None
    extracted_entities: Dict[str, Any] = Field(default_factory=dict)
    routes: List[str] = Field(default_factory=list)
    route_tasks: Dict[str, List[str]] = Field(default_factory=dict)
    intermediate_results: Dict[str, Any] = Field(default_factory=dict)
    session_memory: Dict[str, Any] = Field(default_factory=dict)
    user_memory: Dict[str, Any] = Field(default_factory=dict)
    phase: Optional[str] = None
    error: Optional[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
 
 
class ChatResponse(BaseModel):
    request_id: Optional[str] = None
    session_id: Optional[str] = None
    user_message: Optional[str] = None
    detected_intent: Optional[Any] = None
    answer_view: Optional[str] = None
    response_text: str
    structured_payload: Optional[StructuredResponsePayload] = None
    sources: List[Citation] = Field(default_factory=list)
    follow_up_options: List[str] = Field(default_factory=list)
    debug: Optional[ChatDebugInfo] = None
    error: Optional[str] = None
 
    response: Optional[str] = None
    citations: List[Citation] = Field(default_factory=list)
 
    @classmethod
    def from_state(cls, state) -> "ChatResponse":
        intents: List[str] = []
        sub_intents: Dict[str, List[str]] = {}
        confidence: Optional[float] = None
 
        if getattr(state, "intents", None):
            intents = [
                i.high_level_intent
                for i in state.intents
                if i and getattr(i, "high_level_intent", None)
            ]
 
        if getattr(state, "intent", None):
            if getattr(state.intent, "sub_intents", None):
                sub_intents = state.intent.sub_intents
            confidence = getattr(state.intent, "confidence", None)
 
            if not intents:
                if getattr(state.intent, "intents", None):
                    intents = [i for i in state.intent.intents if i]
                elif getattr(state.intent, "high_level_intent", None):
                    intents = [state.intent.high_level_intent]
 
        routes = list(
            getattr(state, "selected_agents", []) or getattr(state, "routes", [])
        )
        route_tasks = getattr(state, "route_tasks", {}) or {}
 
        structured_payload = None
        if getattr(state, "formatted_response", None):
            try:
                structured_payload = StructuredResponsePayload(**state.formatted_response)
            except Exception:
                structured_payload = None
 
        sources: List[Citation] = []
        for item in getattr(state, "citations", []) or []:
            try:
                if isinstance(item, Citation):
                    sources.append(item)
                else:
                    sources.append(Citation(**item))
            except Exception:
                continue
        if not sources:
            for item in getattr(state, "tool_results", []) or []:
                try:
                    normalized = (
                        item if isinstance(item, ToolExecutionResult)
                        else ToolExecutionResult.model_validate(item)
                    )
                except Exception:
                    continue

                tool_name = normalized.tool
                result = normalized.result
                payload = result.get("_citation") if isinstance(result, dict) else None
                if not payload and tool_name in _TOOL_CITATION_DEFAULTS:
                    payload = _TOOL_CITATION_DEFAULTS[tool_name]
                if not payload:
                    continue
                try:
                    sources.append(Citation(**payload))
                except Exception:
                    continue
        sources = _dedupe_citations(sources)
 
        response_text = getattr(state, "answer", None) or "No response generated."
        request_id = getattr(state, "request_id", None)
        session_id = getattr(state, "session_id", None)
        user_message = getattr(state, "user_message", None) or getattr(
            state, "original_query", None
        )
        detected_intent = _sanitize_for_json(_extract_detected_intent(state))
        error = _sanitize_for_json(getattr(state, "error", None))
 
        debug = ChatDebugInfo(
            request_id=request_id,
            intents=_sanitize_for_json(intents) or [],
            sub_intents=_sanitize_for_json(sub_intents) or {},
            confidence=confidence,
            extracted_entities=_sanitize_for_json(
                getattr(state, "extracted_entities", {}) or {}
            ),
            routes=_sanitize_for_json(routes) or [],
            route_tasks=_sanitize_for_json(route_tasks) or {},
            intermediate_results=_sanitize_for_json(
                getattr(state, "intermediate_results", {}) or {}
            ),
            session_memory=_sanitize_for_json(
                getattr(state, "session_memory", {}) or {}
            ),
            user_memory=_sanitize_for_json(
                getattr(state, "user_memory", {}) or {}
            ),
            phase=_sanitize_for_json((getattr(state, "debug", {}) or {}).get("phase")),
            error=error,
            metrics=_sanitize_for_json(getattr(state, "metrics", {}) or {}),
        )
 
        return cls(
            request_id=request_id,
            session_id=session_id,
            user_message=user_message,
            detected_intent=detected_intent,
            answer_view=_sanitize_for_json(getattr(state, "__dict__", {}).get("answer_view")),
            response_text=response_text,
            structured_payload=structured_payload,
            sources=sources,
            follow_up_options=_sanitize_for_json(
                getattr(state, "follow_up_options", []) or []
            ),
            debug=debug,
            error=error,
            response=response_text,
            citations=sources,
        )


def _dedupe_citations(citations: List[Citation]) -> List[Citation]:
    deduped: Dict[str, Citation] = {}
    ordered_keys: List[str] = []
    for citation in citations:
        key = "|".join(
            [
                str(citation.source_type or ""),
                str(citation.document_name or ""),
                str(citation.page_number or ""),
                str(citation.section or ""),
                str(citation.row_start or ""),
                str(citation.row_end or ""),
                str(citation.sheet_name or ""),
                str(citation.table_name or ""),
                str(citation.api_name or ""),
                str(citation.model_name or ""),
            ]
        )
        if key not in deduped:
            deduped[key] = citation
            ordered_keys.append(key)
            continue
        existing = deduped[key]
        if float(citation.confidence or 0.0) > float(existing.confidence or 0.0):
            deduped[key] = citation
    return [deduped[key] for key in ordered_keys]
