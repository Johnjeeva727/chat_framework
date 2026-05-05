from __future__ import annotations

import inspect
import logging

from fastapi import APIRouter, Request

from app.api.schemas.chat_request import ChatRequest
from app.api.schemas.chat_response import ChatDebugInfo, ChatResponse
from app.core.dependency_injection import (
    provide_audit_logger,
    provide_chat_service,
    provide_rate_limit_service,
)
from app.core.exceptions import AppError, UpstreamServiceError
from app.core.settings import get_settings
from app.domain.services.agent_router import AgentRouter
from app.domain.services.chat_service import ChatService
from app.infrastructure.cache.rate_limit_service import RateLimitService
from app.observability.audit_logs import AuditLogger, utc_now
from app.observability.token_usage import (
    bind_token_usage,
    reset_token_usage,
    token_usage_snapshot,
)

router = APIRouter()
logger = logging.getLogger(__name__)

agent_router = AgentRouter()


def _safe_error_text(error: Exception) -> str:
    try:
        return str(error)
    except Exception:
        return error.__class__.__name__


def _apply_response_redaction(
    chat_service: ChatService,
    response: ChatResponse,
) -> ChatResponse:
    if not hasattr(chat_service, "redact_response_payload"):
        return response
    result = chat_service.redact_response_payload(response.model_dump())
    redacted = ChatResponse.model_validate(result.payload)

    if redacted.debug is None:
        redacted.debug = ChatDebugInfo()

    redacted.debug.metrics["redaction"] = {
        "applied": result.redacted,
        "masked_fields": result.masked_fields,
        "decisions": [decision.model_dump() for decision in result.decisions],
    }
    return redacted


def _ensure_debug(
    response: ChatResponse,
    *,
    request_id: str | None,
    phase: str,
    error: str | None = None,
) -> None:
    if response.debug is None:
        response.debug = ChatDebugInfo(
            request_id=request_id,
            phase=phase,
            error=error,
        )
    else:
        response.debug.request_id = response.debug.request_id or request_id
        response.debug.phase = response.debug.phase or phase
        response.debug.error = response.debug.error or error
    response.debug.metrics["token_usage"] = token_usage_snapshot()


def _request_user_profile(jwt_user) -> dict[str, str | None]:
    return {
        "role": getattr(jwt_user, "role", None) if jwt_user else None,
        "department": getattr(jwt_user, "department", None) if jwt_user else None,
        "designation": getattr(jwt_user, "designation", None) if jwt_user else None,
        "band": getattr(jwt_user, "band", None) if jwt_user else None,
    }


def _resolve_dependency(request: Request, provider):
    override = request.app.dependency_overrides.get(provider)
    resolver = override or provider
    return resolver()


async def _invoke_chat_method(method, /, **kwargs):
    signature = inspect.signature(method)
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    if accepts_kwargs:
        return await method(**kwargs)
    supported_kwargs = {
        name: value
        for name, value in kwargs.items()
        if name in signature.parameters
    }
    return await method(**supported_kwargs)


async def _audit_response(
    *,
    audit_logger: AuditLogger,
    request_id: str | None,
    started_at,
    payload: ChatRequest,
    session_id: str | None,
    user_id: str | None,
    org_id: str | None,
    user_profile: dict[str, str | None],
    response: ChatResponse | dict,
    status: str,
    extra_metadata: dict | None = None,
) -> None:
    await audit_logger.log_chat_exchange(
        request_id=request_id or "unknown-request",
        started_at=started_at,
        completed_at=utc_now(),
        request_payload={
            "message": payload.message,
            "session_id": session_id,
            "user_id": user_id,
            "org_id": org_id,
        },
        response_payload=(
            response.model_dump() if hasattr(response, "model_dump") else response
        ),
        metadata={
            "status": status,
            "user_profile": user_profile,
            **(extra_metadata or {}),
        },
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: Request,
    payload: ChatRequest,
):
    request_id = getattr(request.state, "request_id", None)
    settings = get_settings()
    started_at = utc_now()
    token_scope = bind_token_usage(request_id)
    chat_service: ChatService = _resolve_dependency(request, provide_chat_service)
    rate_limit_service: RateLimitService = _resolve_dependency(request, provide_rate_limit_service)
    audit_logger: AuditLogger = _resolve_dependency(request, provide_audit_logger)

    try:
        jwt_user = getattr(request.state, "user", None)
        session_id = (
            getattr(jwt_user, "session_id", None) if jwt_user else None
        ) or payload.session_id or request_id or "session-unavailable"
        if not session_id:
            raise ValueError("Session ID could not be resolved from JWT")

        user_id = getattr(jwt_user, "user_id", None) if jwt_user else None
        org_id = getattr(jwt_user, "org_id", None) if jwt_user else None
        employee_code = (
            getattr(jwt_user, "emp_id", None) if jwt_user else None
        ) or payload.employee_code
        user_profile = _request_user_profile(jwt_user)

        if settings.rate_limit_enabled:
            user_decision = await rate_limit_service.enforce_limit(
                scope="chat:user",
                identifier=user_id or employee_code or "anonymous",
                limit=settings.rate_limit_user_requests,
            )
            org_decision = await rate_limit_service.enforce_limit(
                scope="chat:org",
                identifier=org_id or user_profile.get("department") or user_id or employee_code or request_id,
                limit=settings.rate_limit_org_requests,
            )
            if not user_decision.allowed or not org_decision.allowed:
                raise AppError(
                    message="Rate limit exceeded. Please retry shortly.",
                    code="RATE_LIMIT_EXCEEDED",
                    status_code=429,
                )

        logger.info(
            "chat_request_context",
            extra={
                "request_id": request_id,
                "session_id": session_id,
                "user_id": user_id,
                "org_id": org_id,
                "employee_code": employee_code,
                "band": user_profile.get("band"),
                "role": user_profile.get("role"),
                "department": user_profile.get("department"),
            },
        )

        try:
            state = await chat_service.process_orchestrated_chat(
                message=payload.message,
                request_id=request_id,
                employee_code=employee_code,
                session_id=session_id,
                user_id=user_id,
                org_id=org_id,
                user_profile=user_profile,
                answer_view=payload.answer_view,
            )
            response = ChatResponse.from_state(state)
            response.session_id = response.session_id or session_id
            _ensure_debug(
                response,
                request_id=request_id,
                phase="orchestrated_chat",
            )
            if getattr(state, "__dict__", {}).get("cache_class") is not None:
                logger.info(
                    "chat_cache_class",
                    extra={
                        "request_id": request_id,
                        "session_id": session_id,
                        "user_id": user_id,
                        "org_id": org_id,
                        "cache_class": str(state.__dict__["cache_class"]),
                    },
                )

            redacted_response = _apply_response_redaction(chat_service, response)
            await _audit_response(
                audit_logger=audit_logger,
                request_id=request_id,
                started_at=started_at,
                payload=payload,
                session_id=session_id,
                user_id=user_id,
                org_id=org_id,
                user_profile=user_profile,
                response=redacted_response,
                status="success",
                extra_metadata={
                    "cache_class": str(state.__dict__.get("cache_class"))
                    if state.__dict__.get("cache_class") is not None
                    else None,
                    "cache": response.debug.metrics.get("cache") if response.debug else None,
                    "answer_view": response.answer_view,
                },
            )
            return redacted_response

        except Exception as exc:
            error_text = _safe_error_text(exc)
            logger.warning(
                "chat_failed_fallback",
                extra={
                    "request_id": request_id,
                    "error": error_text,
                    "session_id": session_id,
                },
            )

            try:
                try:
                    tool_response = await agent_router.route(
                        message=payload.message,
                        employee_code=employee_code,
                    )
                except Exception as tool_error:
                    logger.warning(
                        "tool_fallback_failed",
                        extra={
                            "request_id": request_id,
                            "session_id": session_id,
                            "error": _safe_error_text(tool_error),
                        },
                    )
                    tool_response = None

                if tool_response:
                    fallback = ChatResponse(
                        response=tool_response,
                        response_text=tool_response,
                        session_id=session_id,
                    )
                    phase = "tool_fallback"
                else:
                    fallback_text = await chat_service.simple_chat(payload.message)
                    fallback = ChatResponse(
                        response=fallback_text,
                        response_text=fallback_text,
                        session_id=session_id,
                    )
                    phase = "llm_fallback"

                _ensure_debug(
                    fallback,
                    request_id=request_id,
                    phase=phase,
                    error=error_text,
                )
                redacted_response = _apply_response_redaction(chat_service, fallback)
                await _audit_response(
                    audit_logger=audit_logger,
                    request_id=request_id,
                    started_at=started_at,
                    payload=payload,
                    session_id=session_id,
                    user_id=user_id,
                    org_id=org_id,
                    user_profile=user_profile,
                    response=redacted_response,
                    status="fallback",
                    extra_metadata={"error": error_text},
                )
                return redacted_response
            except Exception:
                logger.exception(
                    "chat_all_fallbacks_failed",
                    extra={
                        "request_id": request_id,
                        "session_id": session_id,
                    },
                )
                await _audit_response(
                    audit_logger=audit_logger,
                    request_id=request_id,
                    started_at=started_at,
                    payload=payload,
                    session_id=session_id,
                    user_id=user_id,
                    org_id=org_id,
                    user_profile=user_profile,
                    response={"error": "LLM service temporarily unavailable"},
                    status="failure",
                )
                raise UpstreamServiceError("LLM service temporarily unavailable")
    finally:
        reset_token_usage(token_scope)


@router.post("/chat/rag", response_model=ChatResponse)
async def chat_rag(
    request: Request,
    payload: ChatRequest,
):
    request_id = getattr(request.state, "request_id", None)
    settings = get_settings()
    started_at = utc_now()
    token_scope = bind_token_usage(request_id)
    chat_service: ChatService = _resolve_dependency(request, provide_chat_service)
    rate_limit_service: RateLimitService = _resolve_dependency(request, provide_rate_limit_service)
    audit_logger: AuditLogger = _resolve_dependency(request, provide_audit_logger)

    try:
        jwt_user = getattr(request.state, "user", None)
        session_id = (
            getattr(jwt_user, "session_id", None) if jwt_user else None
        ) or payload.session_id or request_id or "session-unavailable"
        if not session_id:
            raise ValueError("Session ID could not be resolved from JWT")

        user_id = getattr(jwt_user, "user_id", None) if jwt_user else None
        org_id = getattr(jwt_user, "org_id", None) if jwt_user else None
        user_profile = _request_user_profile(jwt_user)

        if settings.rate_limit_enabled:
            rag_limit = await rate_limit_service.enforce_limit(
                scope="chat_rag:user",
                identifier=user_id or getattr(jwt_user, "emp_id", None) or "anonymous",
                limit=settings.rate_limit_user_requests,
            )
            if not rag_limit.allowed:
                raise AppError(
                    message="Rate limit exceeded. Please retry shortly.",
                    code="RATE_LIMIT_EXCEEDED",
                    status_code=429,
                )

        rag_answer = await _invoke_chat_method(
            chat_service.rag_chat,
            message=payload.message,
            org_id=org_id,
            user_id=user_id,
            employee_code=(getattr(jwt_user, "emp_id", None) if jwt_user else None) or payload.employee_code,
            session_context={"response_profile": user_profile},
            answer_view=payload.answer_view,
        )
        sources = [
            {
                "file": getattr(doc, "document_name", None),
                "folder": getattr(doc, "folder", None),
                "reference": getattr(doc, "reference", None),
            }
            for doc in getattr(rag_answer, "sources", [])
        ]

        response = ChatResponse(
            response=rag_answer.answer,
            response_text=rag_answer.answer,
            answer_view=getattr(rag_answer, "answer_view", None),
            session_id=session_id,
            sources=getattr(rag_answer, "sources", []) or [],
            citations=getattr(rag_answer, "sources", []) or [],
            debug=ChatDebugInfo(
                request_id=request_id,
                phase="rag_chat",
                metrics={
                    "source_count": len(sources),
                    "rag": getattr(rag_answer, "metrics", {}) or {},
                    "answer_view": (getattr(rag_answer, "metrics", {}) or {}).get("answer_view", {}),
                },
                intermediate_results={"sources": sources},
            ),
        )
        _ensure_debug(response, request_id=request_id, phase="rag_chat")
        redacted_response = _apply_response_redaction(chat_service, response)
        await _audit_response(
            audit_logger=audit_logger,
            request_id=request_id,
            started_at=started_at,
            payload=payload,
            session_id=session_id,
            user_id=user_id,
            org_id=org_id,
            user_profile=user_profile,
            response=redacted_response,
            status="success",
            extra_metadata={
                "endpoint": "chat_rag",
                "answer_view": response.answer_view,
            },
        )
        return redacted_response
    except Exception as exc:
        logger.exception(
            "rag_chat_failed",
            extra={
                "request_id": request_id,
                "error": _safe_error_text(exc),
            },
        )
        await _audit_response(
            audit_logger=audit_logger,
            request_id=request_id,
            started_at=started_at,
            payload=payload,
            session_id=getattr(getattr(request.state, "user", None), "session_id", None),
            user_id=getattr(getattr(request.state, "user", None), "user_id", None),
            org_id=getattr(getattr(request.state, "user", None), "org_id", None),
            user_profile=_request_user_profile(getattr(request.state, "user", None)),
            response={"error": "RAG service temporarily unavailable"},
            status="failure",
            extra_metadata={"endpoint": "chat_rag"},
        )
        raise UpstreamServiceError("RAG service temporarily unavailable")
    finally:
        reset_token_usage(token_scope)
