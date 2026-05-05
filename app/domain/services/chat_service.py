from __future__ import annotations
 
import logging
import time
from typing import Any, Dict, List, Optional
 
from app.answer_formatter.service import AnswerFormatterService
from app.core.metrics import observe_cache_event, observe_fallback, observe_rag_execution
from app.core.settings import get_settings
from app.domain.langgraph.graph import LangGraphOrchestrator
from app.domain.langgraph.state import LangGraphState
from app.domain.memory.memory_extractor import MemoryExtractor
from app.domain.memory.memory_manager import MemoryManager
from app.domain.memory.session_memory_schema import SessionMemory
from app.domain.memory.user_memory_schema import UserMemory
from app.domain.schemas.citation_schema import Citation
from app.domain.schemas.redaction_schema import RedactionResult
from app.domain.services.personalization_service import ResponsePersonalizationService
from app.domain.services.redaction_service import RedactionService
from app.metrics.cache_metrics import CacheMetricsService
from app.metrics.providers import MetricsProvider, NoOpMetricsProvider
from app.observability.token_usage import estimate_token_count, token_usage_snapshot
from app.semantic_cache.service import SemanticCacheLookup, SemanticCacheService
 
logger = logging.getLogger(__name__)
 
 
class ChatService:
    _CACHE_BYPASS_TOOL_NAMES = frozenset()

    def __init__(
        self,
        llm,
        rag_service=None,
        context_service=None,
        redis_client=None,
        orchestrator=None,
        memory_manager=None,
        memory_extractor=None,
        request_cache_service=None,
        redaction_service=None,
        personalization_service=None,
        semantic_cache_service: SemanticCacheService | None = None,
        metrics_provider: MetricsProvider | None = None,
        answer_formatter_service: AnswerFormatterService | None = None,
        cache_metrics_service: CacheMetricsService | None = None,
    ) -> None:
        self._llm = llm
        self._rag_service = rag_service
        self._context_service = context_service
        self._redis_client = redis_client
        self._orchestrator = orchestrator
        self._memory_manager = memory_manager or (
            MemoryManager(redis_client) if redis_client else None
        )
        self._memory_extractor = memory_extractor or MemoryExtractor()
        self._request_cache_service = request_cache_service
        self._redaction_service = redaction_service or RedactionService()
        self._personalization_service = (
            personalization_service or ResponsePersonalizationService()
        )
        self._semantic_cache_service = semantic_cache_service
        self._metrics_provider = metrics_provider or NoOpMetricsProvider()
        self._answer_formatter_service = (
            answer_formatter_service or AnswerFormatterService(self._llm)
        )
        self._cache_metrics_service = (
            cache_metrics_service or CacheMetricsService(self._metrics_provider)
        )
        self._settings = get_settings()

    def _message_preview(self, text: str, *, limit: int = 120) -> str:
        normalized = " ".join(str(text or "").split())
        if len(normalized) <= limit:
            return normalized
        return f"{normalized[:limit].rstrip()}... ({len(normalized)} chars)"
 
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _tool_results_bypass_reason(
        self,
        tool_results: Optional[List[Dict[str, Any]]],
    ) -> Optional[str]:
        if not tool_results:
            return None

        tool_names = {
            str(item.get("tool")).strip()
            for item in tool_results
            if isinstance(item, dict) and item.get("tool")
        }

        if not tool_names:
            return "tool_results_present"

        bypassing_tools = sorted(tool_names & self._CACHE_BYPASS_TOOL_NAMES)
        if bypassing_tools:
            return f"live_tool_results:{','.join(bypassing_tools)}"

        return "tool_results_present"

    def _response_cache_bypass_reason(self, state: LangGraphState) -> Optional[str]:
        """Decide whether a completed state should be skipped for chat-response caching."""
        tool_reason = self._tool_results_bypass_reason(getattr(state, "tool_results", None))
        if tool_reason:
            return tool_reason

        answer_text = (state.answer or "").lower()
        configured_no_answer = str(getattr(self._settings, "rag_no_answer_message", "") or "").strip().lower()
        if (
            (configured_no_answer and configured_no_answer in answer_text)
            or "don't have enough information to answer that confidently" in answer_text
            or "don't have specific information regarding" in answer_text
            or "refer to the official policy documents" in answer_text
        ):
            observe_fallback("no_answer_fallback")
            return "no_answer_fallback"

        citations = getattr(state, "citations", None) or []
        if citations and all(
            isinstance(citation, dict) and citation.get("source_type") == "llm_generated"
            for citation in citations
        ):
            observe_fallback("llm_generated_response")
            return "llm_generated_response"

        return None

    def _semantic_cache_query_bypass_reason(
        self,
        *,
        message: str,
        cache_class: Any,
    ) -> Optional[str]:
        normalized_cache_class = str(cache_class or "").strip().lower()
        if normalized_cache_class not in {"org", "global"}:
            return None

        return None

    def _semantic_cache_state_bypass_reason(self, state: LangGraphState) -> Optional[str]:
        return None
 
    def _looks_like_history_reference(self, message: str) -> bool:
        text = (message or "").strip().lower()
    
        history_patterns = [
            "what did i ask",
            "what was my previous question",
            "what did i say earlier",
            "what was my earlier question",
            "previous question",
            "previous message",
            "earlier message",
            "earlier question",
            "last question",
            "last message",
            "refer to previous",
            "from earlier",
            "above message",
            "my last prompt",
            "the previous one",
            "the earlier one",
            "list all things asked before",
            "list all questions asked before",
            "show all previous questions",
            "what all did i ask",
            "everything i asked before",
            "all the things i asked",
            "all previous asks",
        ]
 
        return any(pattern in text for pattern in history_patterns)

    def _is_question_list_request(self, message: str) -> bool:
        text = (message or "").strip().lower()
        list_patterns = [
            "list all things asked before",
            "list all questions asked before",
            "show all previous questions",
            "what all did i ask",
            "everything i asked before",
            "all the things i asked",
            "all previous asks",
            "what all have i asked",
            "what have i asked before",
            "list my previous questions",
        ]
        return any(pattern in text for pattern in list_patterns)

    def _build_previous_questions_response(
        self,
        message: str,
        history: List[Dict[str, Any]],
    ) -> str:
        current_text = (message or "").strip().lower()
        questions = [
            item.get("content", "").strip()
            for item in history
            if item.get("role") == "user" and item.get("content")
        ]
        filtered_questions = [
            question
            for question in questions
            if question.strip().lower() != current_text
        ]

        if not filtered_questions:
            return "You have not asked anything earlier in this session yet."

        numbered = "\n".join(
            f"{idx}. {question}"
            for idx, question in enumerate(filtered_questions, start=1)
        )
        return f"Here are the previous questions you asked in this session:\n{numbered}"
  
    def _format_conversation_history(
        self,
        history: List[Dict[str, Any]],
        max_turns: int = 30,
    ) -> str:
        if not history:
            return "No previous conversation."
 
        trimmed = history[-max_turns:]
        lines: List[str] = []
 
        for item in trimmed:
            role = item.get("role", "unknown").capitalize()
            content = item.get("content", "")
            if content:
                lines.append(f"{role}: {content}")
 
        return "\n".join(lines) if lines else "No previous conversation."
 
    async def _natural_history_reference_response(self, previous_message: str) -> str:
        prompt = f"""
You are an enterprise AI assistant.
 
The user is asking what they asked earlier in this same session.
 
Previous user message:
{previous_message}
 
Instructions:
- Answer naturally.
- Do not put the previous message in quotes.
- Do not repeat the previous message verbatim unless absolutely necessary.
- Paraphrase it in a human, concise way.
- Keep it to one sentence.
 
Return only the final answer.
""".strip()
 
        try:
            return await self._llm.generate(prompt)
        except Exception:
            logger.exception("Natural history reference generation failed")
            return "You were referring to something you asked earlier in this session."
 
    async def _memory_aware_fallback(
        self,
        message: str,
        state: Optional[LangGraphState] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        session_summary: Optional[str] = None,
    ) -> str:
        history = conversation_history or []
        text = (message or "").strip().lower()
 
        user_only = [
            item.get("content", "").strip()
            for item in history
            if item.get("role") == "user" and item.get("content")
        ]

        if self._is_question_list_request(message):
            return self._build_previous_questions_response(message, history)
 
        if self._looks_like_history_reference(message):
            if not user_only:
                return "You have not asked anything earlier in this session yet."
    
            current_text = text
            filtered_user_only = [
                m for m in user_only if m.strip().lower() != current_text
            ]
 
            target_message = filtered_user_only[-1] if filtered_user_only else user_only[-1]
            return await self._natural_history_reference_response(target_message)
    
        history_text = self._format_conversation_history(
            history,
            max_turns=self._settings.session_history_turn_limit * 2,
        )
        summary_text = session_summary or "No session summary."
        personalization_instruction = self._personalization_instruction(state)
 
        prompt = f"""
You are an enterprise AI assistant.
 
Previous conversation:
{history_text}
 
Session summary:
{summary_text}
 
Current user message:
{message}
 
Instructions:
- Answer ONLY from the conversation history and session summary shown above.
- Do not use outside knowledge.
- If the user refers to something said earlier in the same session, use the conversation history above.
- If the answer is not present in the history, say so honestly.
{personalization_instruction}
""".strip()
  
        return await self._llm.generate(prompt)

    def _llm_citation(self) -> dict[str, Any]:
        """Build a generic LLM-generated citation badge for non-RAG answers."""
        model_name = (
            getattr(self._llm, "model_name", None)
            or getattr(self._llm, "deployment_name", None)
            or getattr(self._llm, "model", None)
            or "configured-llm"
        )
        return Citation(
            source_type="llm_generated",
            model_name=str(model_name),
        ).model_dump()

    def _ensure_llm_citation(self, state: LangGraphState) -> None:
        """Attach an LLM badge when the final answer came from generic/LLM fallback and has no other sources."""
        if getattr(state, "citations", None):
            return
        if getattr(state, "tool_results", None):
            return
        state.citations = [self._llm_citation()]

    def _grounded_fallback_text(self) -> str:
        return (
            "I couldn't verify a grounded answer from the indexed documents for that request. "
            "Please rephrase the question or check the cited policy documents."
        )

    def _cache_allows_session_context(self, cache_class: Any) -> bool:
        return str(cache_class or "").lower() == "user"

    def _normalize_answer_view(self, value: Any) -> str | None:
        normalized = str(value or "").strip().lower()
        return normalized if normalized in {"concise", "detailed"} else None

    def _answer_view_default(self) -> str:
        configured_default = self._normalize_answer_view(
            getattr(self._settings, "answer_view_default", None)
        )
        if configured_default:
            return configured_default
        return self._answer_formatter_service.default_mode()

    def _memory_value(self, memory: Any, key: str) -> Any:
        if memory is None:
            return None
        if isinstance(memory, dict):
            return memory.get(key)
        return getattr(memory, key, None)

    async def _load_answer_view_user_memory(
        self,
        *,
        user_id: str | None,
        employee_code: str | None,
    ) -> UserMemory | dict[str, Any] | None:
        if not self._memory_manager:
            return None

        principal_id = user_id or employee_code
        if not principal_id:
            return None

        try:
            return await self._memory_manager.get_user_memory(
                user_id=principal_id,
                employee_code=employee_code,
            )
        except Exception:
            logger.warning(
                "answer_view_user_memory_load_failed",
                extra={"user_id": user_id, "employee_code": employee_code},
            )
            return None

    def _resolve_answer_view(
        self,
        *,
        requested_answer_view: str | None = None,
        state: Optional[LangGraphState] = None,
        loaded_user_memory: Any = None,
    ) -> tuple[str, str]:
        candidates = [
            loaded_user_memory,
            state.__dict__.get("_loaded_user_memory") if state is not None else None,
            getattr(state, "user_memory", None) if state is not None else None,
        ]
        for candidate in candidates:
            preferred = self._normalize_answer_view(
                self._memory_value(candidate, "preferred_response_style")
            )
            if preferred:
                return preferred, "user_memory"

        requested = self._normalize_answer_view(requested_answer_view)
        if requested:
            return requested, "request"

        return self._answer_view_default(), "config"

    def _set_answer_view_state(
        self,
        *,
        state: Optional[LangGraphState],
        raw_answer: str,
        formatted_answer: str,
        mode: str,
        source: str,
        applied: bool,
        from_cache: bool = False,
    ) -> None:
        if state is None:
            return
        state.__dict__["answer_raw"] = raw_answer
        state.__dict__["answer_view"] = mode
        state.__dict__["answer_view_source"] = source
        state.metrics["answer_view"] = {
            "mode": mode,
            "source": source,
            "applied": applied,
            "from_cache": from_cache,
            "raw_length": len(raw_answer or ""),
            "formatted_length": len(formatted_answer or ""),
        }

    async def _apply_answer_view(
        self,
        *,
        answer: str,
        requested_answer_view: str | None = None,
        state: Optional[LangGraphState] = None,
        loaded_user_memory: Any = None,
        from_cache: bool = False,
    ) -> tuple[str, str, str]:
        mode, source = self._resolve_answer_view(
            requested_answer_view=requested_answer_view,
            state=state,
            loaded_user_memory=loaded_user_memory,
        )
        formatted_answer = answer
        applied = False
        should_format = self._answer_formatter_service is not None and (
            source != "config"
            or self._answer_formatter_service.apply_default_mode()
        )
        if should_format:
            formatted_answer, applied = await self._answer_formatter_service.format(
                answer=answer,
                mode=mode,
                state=state,
            )
        self._set_answer_view_state(
            state=state,
            raw_answer=answer,
            formatted_answer=formatted_answer,
            mode=mode,
            source=source,
            applied=applied,
            from_cache=from_cache,
        )
        return formatted_answer, mode, source

    async def _resolve_cached_answer(
        self,
        *,
        cached_payload: Dict[str, Any],
        requested_answer_view: str | None = None,
        state: Optional[LangGraphState] = None,
        loaded_user_memory: Any = None,
    ) -> tuple[str, str, str]:
        raw_answer = str(cached_payload.get("answer_raw") or cached_payload.get("answer") or "")
        mode, source = self._resolve_answer_view(
            requested_answer_view=requested_answer_view,
            state=state,
            loaded_user_memory=loaded_user_memory,
        )
        if (
            self._answer_formatter_service is None
            or not self._answer_formatter_service.apply_on_cache_hit()
        ):
            self._set_answer_view_state(
                state=state,
                raw_answer=raw_answer,
                formatted_answer=raw_answer,
                mode=mode,
                source=source,
                applied=False,
                from_cache=True,
            )
            return raw_answer, mode, source

        return await self._apply_answer_view(
            answer=raw_answer,
            requested_answer_view=requested_answer_view,
            state=state,
            loaded_user_memory=loaded_user_memory,
            from_cache=True,
        )

    def _build_cache_payload(
        self,
        state: LangGraphState,
        *,
        response_latency_ms: float | None = None,
    ) -> Dict[str, Any]:
        answer_view = state.__dict__.get("answer_view")
        answer_views: Dict[str, str] = {}
        if answer_view and state.answer:
            answer_views[str(answer_view)] = state.answer

        response_metadata: Dict[str, Any] = {}
        if response_latency_ms is not None:
            response_metadata["origin_response_latency_ms"] = response_latency_ms

        return {
            "answer": state.answer,
            "answer_raw": state.__dict__.get("answer_raw") or state.answer,
            "answer_views": answer_views,
            "citations": getattr(state, "citations", []) or [],
            "metrics": getattr(state, "metrics", {}) or {},
            "token_usage": token_usage_snapshot(),
            "response_metadata": response_metadata,
            "session_summary": state.session_summary,
            "conversation_history": state.conversation_history[-6:]
            if state.conversation_history
            else [],
        }

    def _hydrate_cached_state(
        self,
        *,
        message: str,
        cached_payload: Dict[str, Any],
        request_id: str | None,
        session_id: str | None,
        user_id: str | None,
        org_id: str | None,
        cache_class: Any,
    ) -> LangGraphState:
        state = LangGraphState(
            user_message=message,
            request_id=request_id,
            session_id=session_id,
            user_id=user_id,
            org_id=org_id,
        )
        if self._cache_allows_session_context(cache_class):
            state.session_summary = cached_payload.get("session_summary")
            state.conversation_history = cached_payload.get("conversation_history") or []
        else:
            state.session_summary = None
            state.conversation_history = []
        state.citations = cached_payload.get("citations") or []
        state.__dict__["cache_class"] = cache_class
        return state

    def _record_cache_context(
        self,
        *,
        state: LangGraphState,
        provider: str,
        hit: bool,
        score: float,
        reason: str | None,
        cache_class: Any,
        lookup_latency_ms: float = 0.0,
        response_latency_ms: float | None = None,
        latency_saved_ms: float | None = None,
        validation_score: float | None = None,
        tokens_saved: Dict[str, float] | None = None,
        semantic_debug: Dict[str, Any] | None = None,
    ) -> None:
        cache_context = {
            "provider": provider,
            "hit": hit,
            "score": score,
            "reason": reason,
            "cache_class": str(cache_class) if cache_class is not None else None,
            "lookup_latency_ms": lookup_latency_ms,
        }
        if response_latency_ms is not None:
            cache_context["response_latency_ms"] = response_latency_ms
        if latency_saved_ms is not None:
            cache_context["latency_saved_ms"] = latency_saved_ms
        if validation_score is not None:
            cache_context["validation_score"] = validation_score
        if tokens_saved:
            cache_context["tokens_saved"] = tokens_saved
        if semantic_debug:
            cache_context["semantic_debug"] = semantic_debug
        state.metrics["cache"] = cache_context
        state.__dict__["cache_class"] = cache_class

    def _record_response_latency(
        self,
        *,
        cache_hit: bool,
        provider: str,
        latency_ms: float,
    ) -> None:
        metric_name = (
            "chat_response_latency_with_cache_ms"
            if cache_hit
            else "chat_response_latency_without_cache_ms"
        )
        self._metrics_provider.observe(
            metric_name,
            latency_ms,
            tags={"provider": provider},
        )

    def _semantic_cache_token_savings(
        self,
        cached_payload: Dict[str, Any],
    ) -> Dict[str, float]:
        token_usage = cached_payload.get("token_usage")
        actual_total = 0.0
        if isinstance(token_usage, dict):
            try:
                actual_total = float(token_usage.get("total_tokens") or 0.0)
            except (TypeError, ValueError):
                actual_total = 0.0

        raw_answer = str(cached_payload.get("answer_raw") or cached_payload.get("answer") or "")
        estimated_total = float(
            estimate_token_count(
                raw_answer,
                model_name=(
                    getattr(self._llm, "model_name", None)
                    or getattr(self._llm, "deployment_name", None)
                    or getattr(self._llm, "model", None)
                ),
            )
        ) if raw_answer else 0.0

        return {
            "actual": actual_total,
            "estimated": estimated_total,
        }

    def _cache_latency_saved_ms(
        self,
        *,
        cached_payload: Dict[str, Any],
        response_latency_ms: float,
        fallback_latency_ms: float = 0.0,
    ) -> float:
        metadata = cached_payload.get("response_metadata")
        origin_latency_ms = 0.0
        if isinstance(metadata, dict):
            try:
                origin_latency_ms = float(metadata.get("origin_response_latency_ms") or 0.0)
            except (TypeError, ValueError):
                origin_latency_ms = 0.0
        origin_latency_ms = max(origin_latency_ms, float(fallback_latency_ms or 0.0))
        return max(0.0, origin_latency_ms - response_latency_ms)

    def _preferred_token_savings(
        self,
        token_savings: Dict[str, float],
    ) -> float:
        actual = float(token_savings.get("actual") or 0.0)
        if actual > 0.0:
            return actual
        return float(token_savings.get("estimated") or 0.0)

    def _record_cache_savings_metrics(
        self,
        *,
        provider: str,
        token_savings: Dict[str, float],
        latency_saved_ms: float,
    ) -> None:
        normalized_provider = str(provider or "unknown").strip().lower()
        for basis, value in token_savings.items():
            if float(value or 0.0) <= 0.0:
                continue
            self._metrics_provider.observe(
                "cache_tokens_saved",
                float(value),
                tags={"provider": normalized_provider, "basis": basis},
            )
            if normalized_provider == "semantic":
                self._metrics_provider.observe(
                    "semantic_cache_tokens_saved",
                    float(value),
                    tags={"provider": normalized_provider, "basis": basis},
                )
        if latency_saved_ms > 0.0:
            self._metrics_provider.observe(
                "cache_latency_saved_ms",
                latency_saved_ms,
                tags={"provider": normalized_provider},
            )
            if normalized_provider == "semantic":
                self._metrics_provider.observe(
                    "semantic_cache_latency_saved_ms",
                    latency_saved_ms,
                    tags={"provider": normalized_provider},
                )

    def _semantic_cache_scope(
        self,
        *,
        cache_class: Any,
        user_id: str | None,
        org_id: str | None,
        session_id: str | None,
    ) -> str:
        semantic_cfg = self._settings.config.get("semantic_cache", {}) or {}
        scope_prefix = str(
            getattr(self._settings, "semantic_cache_scope_prefix", None)
            or semantic_cfg.get("scope_prefix")
            or "chat"
        ).strip()
        normalized_cache_class = str(cache_class or "").strip().lower()
        if normalized_cache_class == "user":
            return f"{scope_prefix}:user:{user_id or 'anonymous'}:{session_id or 'no-session'}"
        if normalized_cache_class == "org":
            return f"{scope_prefix}:org:{org_id or 'unknown-org'}"
        return f"{scope_prefix}:global"

    def _semantic_context_signature(
        self,
        *,
        cache_class: Any,
        session_id: str | None,
    ) -> str | None:
        if self._cache_allows_session_context(cache_class):
            return session_id or "no-session"
        return None

    def _build_response_profile(self, state: Optional[LangGraphState] = None) -> Dict[str, Any]:
        user_memory = getattr(state, "user_memory", {}) if state is not None else {}
        request_profile = getattr(state, "user_profile", {}) if state is not None else {}
        return self._personalization_service.build_profile(
            request_profile=request_profile,
            user_memory=user_memory,
        )

    def _personalization_instruction(self, state: Optional[LangGraphState] = None) -> str:
        return self._personalization_service.build_instruction(
            self._build_response_profile(state)
        )

    def _build_rag_session_context(self, state: LangGraphState) -> Dict[str, Any]:
        runtime_context = state.__dict__.get("runtime_context", {}) or {}
        return {
            "conversation_history": state.conversation_history or [],
            "last_turns": (state.conversation_history or [])[-2:],
            "session_summary": state.session_summary,
            "linked_session_ids": runtime_context.get("linked_session_ids") or [],
            "related_conversations": runtime_context.get("related_conversations") or [],
            "follow_up": runtime_context.get("follow_up") or {},
            "response_profile": self._build_response_profile(state),
        }

    def _build_turn_metadata(self, state: LangGraphState) -> Dict[str, Any]:
        citations = []
        for item in getattr(state, "citations", []) or []:
            if hasattr(item, "model_dump"):
                citations.append(item.model_dump())
            elif isinstance(item, dict):
                citations.append(item)
            else:
                citations.append({"value": str(item)})
        return {
            "request_id": getattr(state, "request_id", None),
            "intent": getattr(state, "intent", None).model_dump()
            if getattr(state, "intent", None) and hasattr(state.intent, "model_dump")
            else None,
            "selected_agents": getattr(state, "selected_agents", []) or [],
            "citations": citations,
            "metrics": getattr(state, "metrics", {}) or {},
            "token_usage": token_usage_snapshot(),
        }
 
    def _format_tool_results_for_prompt(
        self,
        tool_results: List[Dict[str, Any]],
    ) -> str:
        """
        Format tool results into a structured, readable block for the LLM prompt.
        Each tool result is labelled clearly; list/dict results are pretty-printed
        so the LLM can reason over them without ambiguity.
        """
        import json

        parts: List[str] = []
        for idx, res in enumerate(tool_results, start=1):
            tool_name = res.get("tool") or f"tool_{idx}"
            result = res.get("result")

            if isinstance(result, (dict, list)):
                try:
                    result_text = json.dumps(result, indent=2, ensure_ascii=False, default=str)
                except Exception:
                    result_text = str(result)
            else:
                result_text = str(result) if result is not None else "(no data)"

            parts.append(f"[Tool: {tool_name}]\n{result_text}")

        return "\n\n---\n\n".join(parts) if parts else "(no tool results)"

    async def _generate_final_response(
        self,
        user_query: str,
        tool_results: List[Dict[str, Any]],
        state: Optional[LangGraphState] = None,
        conversation_history: Optional[List[Dict[str, Any]]] = None,
        session_summary: Optional[str] = None,
    ) -> str:
        try:
            formatted_results = self._format_tool_results_for_prompt(tool_results)
            history_text = self._format_conversation_history(conversation_history or [])
            summary_text = session_summary or "No session summary."
            personalization_instruction = self._personalization_instruction(state)

            prompt = f"""
You are an enterprise AI assistant. Your job is to synthesize tool results into a
clear, well-structured, professional response for the user.

Previous conversation:
{history_text}

Session summary:
{summary_text}

Current user message:
{user_query}

Tool Results:
{formatted_results}

Formatting rules (MUST follow):
- Present information in a clean, readable format using markdown when helpful
  (bullet points, numbered lists, bold labels, tables for tabular data).
- DO NOT expose raw JSON keys verbatim — translate them into plain English labels.
  e.g. "leaveType" → "Leave Type", "totalAllocated" → "Total Allocated".
- If the result contains a list of items (e.g. holidays, tickets, leave types),
  present EVERY item from the tool result — do not truncate or summarise the list.
- Group related fields under clear headings where appropriate.
- If multiple tools were called, present each domain's result in its own section
  with a clear heading (e.g. "## Leave Balance", "## IT Tickets").
- If the user refers to an earlier message in the same session, use the
  conversation history above for context.
- If the answer cannot be inferred from history or tool results, say so honestly.
- End with a brief, friendly closing line where appropriate.
{personalization_instruction}
""".strip()

            return await self._llm.generate(prompt)

        except Exception:
            logger.exception("[ChatService] Final response generation failed")
            return "I processed your request but couldn't format the response."
 
    async def simple_chat(self, message: str) -> str:
        logger.info("[ChatService] simple_chat converted to safe grounded fallback")
        return self._grounded_fallback_text()

    def redact_response_payload(self, payload: Dict[str, Any]) -> RedactionResult:
        return self._redaction_service.redact_payload(payload)
 
    async def rag_chat(
        self,
        message: str,
        *,
        org_id: str | None = None,
        user_id: str | None = None,
        employee_code: str | None = None,
        session_context: Optional[Dict[str, Any]] = None,
        answer_view: str | None = None,
    ):
        if not self._rag_service:
            raise RuntimeError("RAG service is not configured")
        self._cache_metrics_service.record_request()
        rag_result = await self._rag_service.answer(
            message,
            org_id=org_id,
            user_id=user_id,
            session_context=session_context,
        )
        if getattr(rag_result, "cache_hit", False):
            token_savings = self._semantic_cache_token_savings(
                {
                    "answer": getattr(rag_result, "answer", ""),
                    "token_usage": ((getattr(rag_result, "metrics", {}) or {}).get("token_usage") or {}),
                }
            )
            self._cache_metrics_service.record_hit(
                provider="semantic",
                latency_saved_ms=float(getattr(rag_result, "latency_improvement_ms", 0.0) or 0.0),
                tokens_saved=self._preferred_token_savings(token_savings),
            )
            self._record_cache_savings_metrics(
                provider="semantic",
                token_savings=token_savings,
                latency_saved_ms=float(getattr(rag_result, "latency_improvement_ms", 0.0) or 0.0),
            )
        else:
            self._cache_metrics_service.record_miss()
        if rag_result and getattr(rag_result, "answer", None):
            loaded_user_memory = await self._load_answer_view_user_memory(
                user_id=user_id,
                employee_code=employee_code,
            )
            original_rag_answer = rag_result.answer
            formatted_answer, mode, source = await self._apply_answer_view(
                answer=original_rag_answer,
                requested_answer_view=answer_view,
                loaded_user_memory=loaded_user_memory,
                from_cache=bool(getattr(rag_result, "cache_hit", False)),
            )
            rag_result.answer = formatted_answer
            metrics = getattr(rag_result, "metrics", {}) or {}
            metrics["answer_view"] = {
                "mode": mode,
                "source": source,
                "applied": formatted_answer != original_rag_answer,
                "from_cache": bool(getattr(rag_result, "cache_hit", False)),
            }
            rag_result.metrics = metrics
            setattr(rag_result, "answer_view", mode)
        return rag_result
 
    # ------------------------------------------------------------------
    # Core orchestration
    # ------------------------------------------------------------------
 
    async def run_orchestrated_chat(
        self,
        message: str,
        request_id: str | None = None,
        employee_code: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        org_id: str | None = None,
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> LangGraphState:
        try:
            history: List[Dict[str, Any]] = []
            session_summary: Optional[str] = None
            runtime_context: Dict[str, Any] = {}
 
            if session_id and self._context_service:
                await self._context_service._repo.get_or_create_session(
                    session_id=session_id,
                    user_id=employee_code,
                )

                built_context = await self._context_service.build_runtime_context(
                    session_id=session_id,
                    employee_code=employee_code,
                    current_message=message,
                )
                history = [item.model_dump() for item in built_context.history]
                session_summary = built_context.summary
                runtime_context = built_context.model_dump()
 
            session_memory: Optional[SessionMemory] = None
            user_memory: Optional[UserMemory] = None
 
            if self._memory_manager and session_id and employee_code:
                session_memory = await self._memory_manager.get_session_memory(session_id)
                # AUDIT-FIX: user-memory lookup must be keyed by authenticated user_id to preserve multi-session isolation.
                principal_id = user_id or employee_code
                if principal_id:
                    user_memory = await self._memory_manager.get_user_memory(
                        user_id=principal_id,
                        employee_code=employee_code,
                    )
 
            if session_memory is not None:
                logger.info(
                    "session_memory_loaded",
                    extra={
                        "component": "ChatService",
                        "session_id": getattr(session_memory, "session_id", None),
                        "turn_count": getattr(session_memory, "turn_count", None),
                        "last_user_message": getattr(session_memory, "last_user_message", None),
                    },
                )

            if user_memory is not None:
                logger.info(
                    "user_memory_loaded",
                    extra={
                        "component": "ChatService",
                        "employee_code": getattr(user_memory, "employee_code", None),
                        "preferred_language": getattr(user_memory, "preferred_language", None),
                        "preferred_response_style": getattr(user_memory, "preferred_response_style", None),
                    },
                )
 
            orchestrator = self._orchestrator or LangGraphOrchestrator()

            state = await orchestrator.run(
                message=message,
                request_id=request_id,
                employee_code=employee_code,
                session_id=session_id,
                conversation_history=history,
                session_summary=session_summary,
                session_memory=session_memory.dict() if session_memory else {},
                user_memory=user_memory.dict() if user_memory else {},
                user_id=user_id,
                org_id=org_id,
            )
 
            state.session_id = session_id
            state.conversation_history = history
            state.session_summary = session_summary
            state.user_message = message
            state.user_profile = user_profile or {}
            if user_memory is not None and getattr(user_memory, "band", None) and not state.user_profile.get("band"):
                state.user_profile["band"] = user_memory.band
            state.metrics["context"] = {
                "linked_session_ids": runtime_context.get("linked_session_ids", []),
                "tokens_used": runtime_context.get("tokens_used", 0),
                "truncated": runtime_context.get("truncated", False),
                "follow_up": runtime_context.get("follow_up", {}),
            }
 
            state.__dict__["_loaded_session_memory"] = session_memory
            state.__dict__["_loaded_user_memory"] = user_memory
            state.__dict__["runtime_context"] = runtime_context
 
            return state
 
        except Exception:
            logger.exception(
                "[ChatService] Orchestrated chat failed",
                extra={
                    "request_id": request_id,
                    "session_id": session_id,
                    "user_id": user_id,
                    "org_id": org_id,
                },
            )
            raise
 
    # ------------------------------------------------------------------
    # Phase 8 — Finalize + extract + persist memory
    # ------------------------------------------------------------------
 
    async def finalize_state_response(
        self,
        state: LangGraphState,
        message: str,
        requested_answer_view: str | None = None,
        loaded_user_memory: Any = None,
    ) -> LangGraphState:
        final_response: Optional[str] = None

        # ── REFUSAL NODE BYPASS ───────────────────────────────────────────────
        # If routed to refusal_node, return the refusal answer immediately.
        # Do NOT run RAG, tool synthesis, or any other fallback.
        is_refusal_only = (
            state.selected_agents == ["refusal_node"]
            or (len(state.selected_agents) == 1 and "refusal_node" in state.selected_agents)
        )
        if is_refusal_only:
            # refusal_node sets state.answer and state.is_final directly.
            # Return immediately — do NOT run RAG, tools, or any fallback.
            refusal_answer = getattr(state, "answer", None) or (
                "I'm sorry, I couldn't process that request. "
                "Please rephrase it or contact your support team if you need additional help."
            )
            refusal_answer, _, _ = await self._apply_answer_view(
                answer=refusal_answer,
                requested_answer_view=requested_answer_view,
                state=state,
                loaded_user_memory=loaded_user_memory,
            )
            state.set_answer(refusal_answer)
            state.is_final = True
            return state
        # ─────────────────────────────────────────────────────────────────────

        generic_tasks = state.route_tasks.get("generic_node", [])
        is_generic_only = (state.selected_agents == ["generic_node"]) or (
            len(state.selected_agents) == 1 and "generic_node" in state.selected_agents
        )
 
        history_reference = self._looks_like_history_reference(message)
 
        if getattr(state, "tool_results", None):
            final_response = await self._generate_final_response(
                user_query=message,
                tool_results=state.tool_results,
                state=state,
                conversation_history=state.conversation_history,
                session_summary=state.session_summary,
            )
 
        elif is_generic_only and (history_reference or "GENERAL_QUERY" in generic_tasks):
            # Keep history references dynamic and non-cached, but for generic document
            # questions first attempt grounded retrieval before LLM fallback.
            if history_reference:
                logger.info("[ChatService] Using memory-aware fallback for history reference")
                final_response = await self._memory_aware_fallback(
                    message=message,
                    state=state,
                    conversation_history=state.conversation_history,
                    session_summary=state.session_summary,
                )
                self._ensure_llm_citation(state)
            elif self._rag_service:
                logger.info("[ChatService] Generic query detected -> trying RAG first")
                try:
                    rag_result = await self._rag_service.answer(
                        message,
                        org_id=state.org_id,
                        user_id=state.user_id,
                        session_context=self._build_rag_session_context(state),
                    )
                except Exception:
                    logger.exception("[ChatService] RAG attempt failed for generic query")
                    rag_result = None

                rag_answer = getattr(rag_result, "answer", None) if rag_result else None
                rag_has_answer = bool(getattr(rag_result, "has_answer", bool(rag_answer)))
                rag_sources = getattr(rag_result, "sources", None) or []
                if rag_result is not None:
                    state.metrics["rag"] = getattr(rag_result, "metrics", {}) or {}
                if rag_result is not None:
                    observe_rag_execution(rag_has_answer, bool(getattr(rag_result, "cache_hit", False)))
                if rag_answer and rag_has_answer:
                    final_response = rag_answer
                    if rag_sources and not getattr(state, "citations", None):
                        state.citations = [
                            source.model_dump() if hasattr(source, "model_dump") else source
                            for source in rag_sources
                        ]
                elif (
                    rag_answer
                    and rag_sources
                    and bool(self._settings.allow_low_confidence_rag_answer)
                ):
                    logger.info("[ChatService] Generic query returning low-confidence grounded RAG response")
                    final_response = rag_answer
                    if not getattr(state, "citations", None):
                        state.citations = [
                            source.model_dump() if hasattr(source, "model_dump") else source
                            for source in rag_sources
                        ]
                else:
                    observe_fallback("generic_query_weak_rag_evidence")
                    logger.info("[ChatService] Generic query had weak RAG evidence -> grounded abstention")
                    final_response = rag_answer or self._grounded_fallback_text()
                    if rag_sources and not getattr(state, "citations", None):
                        state.citations = [
                            source.model_dump() if hasattr(source, "model_dump") else source
                            for source in rag_sources
                        ]
            else:
                logger.info("[ChatService] Generic query without RAG service -> grounded abstention")
                final_response = self._grounded_fallback_text()

        elif getattr(state, "answer", None):
            final_response = state.answer
            if set(state.selected_agents or []) & {"small_talk_node", "generic_node"}:
                self._ensure_llm_citation(state)

        elif self._rag_service:
            logger.info("[ChatService] No tools/direct answer -> trying RAG fallback")
 
            try:
                rag_result = await self._rag_service.answer(
                    message,
                    org_id=state.org_id,
                    user_id=state.user_id,
                    session_context=self._build_rag_session_context(state),
                )
                final_response = rag_result.answer if rag_result and rag_result.answer else None
                if rag_result is not None:
                    state.metrics["rag"] = getattr(rag_result, "metrics", {}) or {}
                    observe_rag_execution(
                        bool(getattr(rag_result, "has_answer", bool(final_response))),
                        bool(getattr(rag_result, "cache_hit", False)),
                    )
            except Exception:
                observe_fallback("rag_finalize_exception")
                logger.warning("[ChatService] RAG fallback failed during finalize")
                final_response = None
 
        if not final_response:
            observe_fallback("memory_aware_fallback")
            logger.info("[ChatService] No tools or direct answer -> memory-aware fallback")
            final_response = await self._memory_aware_fallback(
                message=message,
                state=state,
                conversation_history=state.conversation_history,
                session_summary=state.session_summary,
            )
            self._ensure_llm_citation(state)
 
        final_response, _, _ = await self._apply_answer_view(
            answer=final_response,
            requested_answer_view=requested_answer_view,
            state=state,
            loaded_user_memory=loaded_user_memory,
        )
        if set(state.selected_agents or []) & {"small_talk_node", "generic_node"} and not (
            getattr(state, "citations", None) or []
        ):
            self._ensure_llm_citation(state)
        state.set_answer(final_response)
        logger.info(
            "chat_finalized",
            extra={
                "request_id": getattr(state, "request_id", None),
                "session_id": getattr(state, "session_id", None),
                "user_id": getattr(state, "user_id", None),
                "org_id": getattr(state, "org_id", None),
                "intent": getattr(state, "intent", None),
                "sub_intent": getattr(state, "sub_intent", None),
                "selected_nodes": getattr(state, "selected_agents", None),
                "policy_query_mode": getattr(state, "policy_query_mode", None),
                "tool_count": len(getattr(state, "tool_results", None) or []),
                "citation_count": len(getattr(state, "citations", None) or []),
                "answer_view": state.__dict__.get("answer_view"),
            },
        )
 
        if state.session_id and self._context_service and final_response:
            await self._context_service.save_turn(
                session_id=state.session_id,
                user_message=message,
                assistant_message=final_response,
                user_metadata={
                    "request_id": getattr(state, "request_id", None),
                    "cache_class": str(state.__dict__.get("cache_class"))
                    if state.__dict__.get("cache_class") is not None
                    else None,
                },
                assistant_metadata=self._build_turn_metadata(state),
            )
 
            updated_history = await self._context_service.load_history(
                state.session_id,
                limit=self._settings.session_history_turn_limit,
            )
 
            await self._context_service.maybe_update_summary(
                session_id=state.session_id,
                history=updated_history,
            )
 
            state.conversation_history = updated_history
            state.session_summary = await self._context_service.load_summary(state.session_id)
 
        await self._update_memory_after_turn(
            state=state,
            final_response=final_response,
        )
 
        state.add_debug("phase", "orchestrated_chat")
        return state
 
    async def _update_memory_after_turn(
        self,
        state: LangGraphState,
        final_response: Optional[str],
    ) -> None:
        if not self._memory_manager:
            return
 
        existing_session: Optional[SessionMemory] = state.__dict__.get("_loaded_session_memory")
        existing_user: Optional[UserMemory] = state.__dict__.get("_loaded_user_memory")
 
        if existing_session is not None:
            updated_session = self._memory_extractor.extract_session(
                state=state,
                existing=existing_session,
                final_response=final_response,
            )
 
            updated_session.last_user_message = state.user_message
            await self._memory_manager.save_session_memory(updated_session)
 
            if hasattr(updated_session, "to_dict"):
                state.session_memory = updated_session.to_dict()
            else:
                state.session_memory = updated_session.dict()
 
        if existing_user is not None:
            updated_user = self._memory_extractor.extract_user(
                state=state,
                existing=existing_user,
            )
 
            await self._memory_manager.save_user_memory(updated_user)
 
            if hasattr(updated_user, "to_dict"):
                state.user_memory = updated_user.to_dict()
            else:
                state.user_memory = updated_user.dict()
 
        if state.session_memory:
            logger.info(
                "session_memory_updated",
                extra={
                    "component": "ChatService",
                    "session_id": state.session_memory.get("session_id"),
                    "turn_count": state.session_memory.get("turn_count"),
                    "last_user_message": state.session_memory.get("last_user_message"),
                    "intent": getattr(state, "intent", None),
                    "sub_intent": getattr(state, "sub_intent", None),
                },
            )

        if state.user_memory:
            logger.info(
                "user_memory_updated",
                extra={
                    "component": "ChatService",
                    "employee_code": state.user_memory.get("employee_code"),
                    "preferred_language": state.user_memory.get("preferred_language"),
                    "preferred_response_style": state.user_memory.get("preferred_response_style"),
                    "intent": getattr(state, "intent", None),
                    "sub_intent": getattr(state, "sub_intent", None),
                },
            )
 
    # ------------------------------------------------------------------
    # Single public method for route/controller usage
    # ------------------------------------------------------------------
 
    async def process_orchestrated_chat(
        self,
        message: str,
        request_id: str | None = None,
        employee_code: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        org_id: str | None = None,
        user_profile: Optional[Dict[str, Any]] = None,
        answer_view: str | None = None,
    ) -> LangGraphState:
        # Assessment note:
        # - Semantic caching is already integrated in the main request/response flow here.
        # - Conversation context, summaries, and follow-up analysis already load in run_orchestrated_chat.
        # - The missing work is downstream handoff of that context and shared token-budget enforcement.
        started_at = time.perf_counter()
        self._cache_metrics_service.record_request()
        cache_decision = None
        semantic_lookup = SemanticCacheLookup(hit=False)
        semantic_skip_reason: str | None = None
        loaded_user_memory = await self._load_answer_view_user_memory(
            user_id=user_id,
            employee_code=employee_code,
        )

        if self._request_cache_service:
            cache_decision = self._request_cache_service.classify(
                message=message,
                user_id=user_id,
                org_id=org_id,
                route="chat",
            )
            if cache_decision.cacheable:
                cached = await self._request_cache_service.get(cache_decision)
                if cached:
                    state = self._hydrate_cached_state(
                        message=message,
                        cached_payload=cached,
                        request_id=request_id,
                        session_id=session_id,
                        user_id=user_id,
                        org_id=org_id,
                        cache_class=cache_decision.cache_class,
                    )
                    cached_answer, _, _ = await self._resolve_cached_answer(
                        cached_payload=cached,
                        requested_answer_view=answer_view,
                        state=state,
                        loaded_user_memory=loaded_user_memory,
                    )
                    state.set_answer(cached_answer)
                    response_latency_ms = (time.perf_counter() - started_at) * 1000.0
                    token_savings = self._semantic_cache_token_savings(cached)
                    latency_saved_ms = self._cache_latency_saved_ms(
                        cached_payload=cached,
                        response_latency_ms=response_latency_ms,
                    )
                    self._record_cache_savings_metrics(
                        provider="request",
                        token_savings=token_savings,
                        latency_saved_ms=latency_saved_ms,
                    )
                    self._cache_metrics_service.record_hit(
                        provider="request",
                        latency_saved_ms=latency_saved_ms,
                        tokens_saved=self._preferred_token_savings(token_savings),
                    )
                    self._record_cache_context(
                        state=state,
                        provider="request",
                        hit=True,
                        score=1.0,
                        reason="request_cache_hit",
                        cache_class=cache_decision.cache_class,
                        lookup_latency_ms=0.0,
                        response_latency_ms=response_latency_ms,
                        latency_saved_ms=latency_saved_ms,
                        tokens_saved=token_savings,
                    )
                    self._record_response_latency(
                        cache_hit=True,
                        provider="request",
                        latency_ms=response_latency_ms,
                    )
                    observe_cache_event(cache_decision.cache_class, "hit")
                    logger.info(
                        "chat_response_cache_hit",
                        extra={
                            "cache_class": cache_decision.cache_class,
                            "request_id": request_id,
                            "answer_view": state.metrics.get("answer_view", {}),
                            "cache": {
                                "hit": True,
                                "score": 1.0,
                                "reason": "request_cache_hit",
                            },
                        },
                    )
                    state.add_debug("phase", "orchestrated_chat_cache_hit")
                    return state

        if self._semantic_cache_service and cache_decision is not None:
            semantic_skip_reason = (
                self._semantic_cache_query_bypass_reason(
                    message=message,
                    cache_class=cache_decision.cache_class,
                )
                or self._semantic_cache_service.skip_reason_for(
                    query=message,
                    cache_class=str(cache_decision.cache_class),
                    cacheable=cache_decision.cacheable,
                    bypass_reason=cache_decision.bypass_reason,
                )
            )
            if semantic_skip_reason:
                self._semantic_cache_service.record_skip(
                    reason=semantic_skip_reason,
                    cache_class=str(cache_decision.cache_class),
                )
                observe_cache_event(cache_decision.cache_class, "semantic_skip")
                logger.info(
                    "chat_semantic_cache_skipped",
                    extra={
                        "cache_class": cache_decision.cache_class,
                        "request_id": request_id,
                        "cache": {
                            "hit": False,
                            "score": 0.0,
                            "reason": semantic_skip_reason,
                        },
                    },
                )
            else:
                semantic_lookup = await self._semantic_cache_service.lookup(
                    query=message,
                    scope=self._semantic_cache_scope(
                        cache_class=cache_decision.cache_class,
                        user_id=user_id,
                        org_id=org_id,
                        session_id=session_id,
                    ),
                    context_signature=self._semantic_context_signature(
                        cache_class=cache_decision.cache_class,
                        session_id=session_id,
                    ),
                )
                if semantic_lookup.hit and semantic_lookup.entry:
                    cached_payload = semantic_lookup.entry.get("response_payload") or {}
                    state = self._hydrate_cached_state(
                        message=message,
                        cached_payload=cached_payload,
                        request_id=request_id,
                        session_id=session_id,
                        user_id=user_id,
                        org_id=org_id,
                        cache_class=cache_decision.cache_class,
                    )
                    cached_answer, _, _ = await self._resolve_cached_answer(
                        cached_payload=cached_payload,
                        requested_answer_view=answer_view,
                        state=state,
                        loaded_user_memory=loaded_user_memory,
                    )
                    state.set_answer(cached_answer)
                    response_latency_ms = (time.perf_counter() - started_at) * 1000.0
                    token_savings = self._semantic_cache_token_savings(cached_payload)
                    self._record_cache_savings_metrics(
                        provider="semantic",
                        token_savings=token_savings,
                        latency_saved_ms=semantic_lookup.latency_improvement_ms,
                    )
                    self._cache_metrics_service.record_hit(
                        provider="semantic",
                        latency_saved_ms=semantic_lookup.latency_improvement_ms,
                        tokens_saved=self._preferred_token_savings(token_savings),
                    )
                    self._record_cache_context(
                        state=state,
                        provider="semantic",
                        hit=True,
                        score=semantic_lookup.similarity_score,
                        reason=None,
                        cache_class=cache_decision.cache_class,
                        lookup_latency_ms=semantic_lookup.lookup_latency_ms,
                        response_latency_ms=response_latency_ms,
                        latency_saved_ms=semantic_lookup.latency_improvement_ms,
                        validation_score=semantic_lookup.validation_score,
                        tokens_saved=token_savings,
                        semantic_debug=semantic_lookup.debug,
                    )
                    self._record_response_latency(
                        cache_hit=True,
                        provider="semantic",
                        latency_ms=response_latency_ms,
                    )
                    observe_cache_event(cache_decision.cache_class, "semantic_hit")
                    logger.info(
                        "chat_semantic_cache_hit",
                        extra={
                            "cache_class": cache_decision.cache_class,
                            "request_id": request_id,
                            "answer_view": state.metrics.get("answer_view", {}),
                            "cache": {
                                "hit": True,
                                "score": semantic_lookup.similarity_score,
                                "reason": None,
                            },
                            "semantic_debug": semantic_lookup.debug,
                        },
                    )
                    state.add_debug("phase", "orchestrated_chat_semantic_cache_hit")
                    return state

                observe_cache_event(
                    cache_decision.cache_class,
                    "semantic_miss",
                )
                logger.info(
                    "chat_semantic_cache_miss",
                    extra={
                        "cache_class": cache_decision.cache_class,
                        "request_id": request_id,
                        "cache": {
                            "hit": False,
                            "score": semantic_lookup.similarity_score,
                            "reason": semantic_lookup.reason,
                        },
                        "semantic_debug": semantic_lookup.debug,
                    },
                )

        state = await self.run_orchestrated_chat(
            message=message,
            request_id=request_id,
            employee_code=employee_code,
            session_id=session_id,
            user_id=user_id,
            org_id=org_id,
            user_profile=user_profile,
        )
 
        state = await self.finalize_state_response(
            state=state,
            message=message,
            requested_answer_view=answer_view,
            loaded_user_memory=loaded_user_memory,
        )

        response_latency_ms = (time.perf_counter() - started_at) * 1000.0
        self._record_response_latency(
            cache_hit=False,
            provider="none",
            latency_ms=response_latency_ms,
        )
        self._cache_metrics_service.record_miss()

        bypass_reason = None
        if cache_decision and cache_decision.cacheable and state.answer:
            bypass_reason = self._response_cache_bypass_reason(state)
            if bypass_reason:
                observe_cache_event(cache_decision.cache_class, "bypass")
                logger.info(
                    "chat_response_cache_bypassed",
                    extra={
                        "reason": bypass_reason,
                        "cache_class": cache_decision.cache_class,
                        "request_id": request_id,
                        "cache": {
                            "hit": False,
                            "score": semantic_lookup.similarity_score,
                            "reason": bypass_reason,
                        },
                    },
                )
            else:
                observe_cache_event(cache_decision.cache_class, "store")
                await self._request_cache_service.set(
                    cache_decision,
                    self._build_cache_payload(
                        state,
                        response_latency_ms=response_latency_ms,
                    ),
                )
            state.__dict__["cache_class"] = cache_decision.cache_class
        elif cache_decision:
            state.__dict__["cache_class"] = cache_decision.cache_class

        if (
            self._semantic_cache_service
            and cache_decision is not None
            and cache_decision.cacheable
            and state.answer
            and not semantic_skip_reason
        ):
            semantic_store_reason = bypass_reason or self._semantic_cache_state_bypass_reason(state)
            if semantic_store_reason:
                observe_cache_event(cache_decision.cache_class, "semantic_bypass")
                logger.info(
                    "chat_semantic_cache_bypassed",
                    extra={
                        "reason": semantic_store_reason,
                        "cache_class": cache_decision.cache_class,
                        "request_id": request_id,
                        "cache": {
                            "hit": False,
                            "score": semantic_lookup.similarity_score,
                            "reason": semantic_store_reason,
                        },
                    },
                )
            else:
                await self._semantic_cache_service.store(
                    query=message,
                    scope=self._semantic_cache_scope(
                        cache_class=cache_decision.cache_class,
                        user_id=user_id,
                        org_id=org_id,
                        session_id=session_id,
                    ),
                    response_payload=self._build_cache_payload(
                        state,
                        response_latency_ms=response_latency_ms,
                    ),
                    generation_latency_ms=response_latency_ms,
                    context_signature=self._semantic_context_signature(
                        cache_class=cache_decision.cache_class,
                        session_id=session_id,
                    ),
                )
                observe_cache_event(cache_decision.cache_class, "semantic_store")

        if cache_decision is not None:
            cache_reason = semantic_skip_reason or semantic_lookup.reason or bypass_reason or "miss"
            self._record_cache_context(
                state=state,
                provider="semantic" if self._semantic_cache_service else "request",
                hit=False,
                score=semantic_lookup.similarity_score,
                reason=cache_reason,
                cache_class=cache_decision.cache_class,
                lookup_latency_ms=semantic_lookup.lookup_latency_ms,
                response_latency_ms=response_latency_ms,
                validation_score=semantic_lookup.validation_score,
                semantic_debug=semantic_lookup.debug,
            )

        return state
 
    # ------------------------------------------------------------------
    # High-level text-only entry point
    # ------------------------------------------------------------------
 
    async def orchestrated_chat(
        self,
        message: str,
        request_id: str,
        employee_code: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        org_id: str | None = None,
        user_profile: Optional[Dict[str, Any]] = None,
        answer_view: str | None = None,
    ) -> str:
        try:
            state = await self.process_orchestrated_chat(
                message=message,
                request_id=request_id,
                employee_code=employee_code,
                session_id=session_id,
                user_id=user_id,
                org_id=org_id,
                user_profile=user_profile,
                answer_view=answer_view,
            )
 
            return state.answer or "No response generated."
 
        except Exception as e:
            logger.warning(f"[ChatService] Orchestrator failed: {str(e)}")
 
            if self._rag_service:
                try:
                    rag_result = await self._rag_service.answer(
                        message,
                        org_id=org_id,
                        user_id=user_id,
                    )
                    if rag_result and (getattr(rag_result, "has_answer", False) or getattr(rag_result, "sources", None)):
                        return rag_result.answer
                except Exception:
                    logger.warning("[ChatService] RAG fallback also failed")
  
            return await self.simple_chat(message)
