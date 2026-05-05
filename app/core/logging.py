from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import uuid
from contextvars import ContextVar, Token
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.masking import mask_sensitive_text, mask_sensitive_value
from app.core.metrics import observe_request, track_active_request
from app.core.settings import get_settings


_request_id_ctx_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
_STANDARD_RECORD_FIELDS = set(logging.makeLogRecord({}).__dict__.keys())
_MESSAGE_PREFIX_RE = re.compile(r"^\[(?P<component>[^\]]+)\]\s*(?P<message>.*)$")
_VERBOSE_TEXT_FIELDS = {
    "message",
    "question",
    "query",
    "query_prefix",
    "incoming_query",
    "cached_query",
    "last_user_message",
}
_BOUNDARY_MESSAGE_SUFFIXES = (
    "_started",
    "_completed",
    "_failed",
    "_hit",
    "_miss",
    "_skipped",
    "_bypassed",
    "_stored",
    "_finalized",
    "_progress",
)


def generate_request_id() -> str:
    return str(uuid.uuid4())


def current_request_id() -> str | None:
    return _request_id_ctx_var.get(None)


def bind_request_id(request_id: str | None) -> Token:
    return _request_id_ctx_var.set(request_id)


def reset_request_id(token: Token) -> None:
    _request_id_ctx_var.reset(token)


def scaffold_tracing() -> None:
    logger = logging.getLogger(__name__)
    logger.info("tracing_scaffold_initialized", extra={"component": "Observability"})


def _normalize_message(record: logging.LogRecord) -> tuple[str, Optional[str]]:
    message = mask_sensitive_text(record.getMessage())
    match = _MESSAGE_PREFIX_RE.match(message)
    if match:
        return match.group("message"), match.group("component")
    return message, None


def _record_context(record: logging.LogRecord) -> Dict[str, Any]:
    context: Dict[str, Any] = {}
    for key, value in record.__dict__.items():
        if key in _STANDARD_RECORD_FIELDS or key.startswith("_"):
            continue
        if value is None:
            continue
        masked = mask_sensitive_value(value, key=key)
        normalized = _normalize_context_value(key, masked)
        if normalized is not None:
            context[key] = normalized
    return context


def _normalize_context_value(key: str, value: Any) -> Any:
    if value in ("", [], {}, ()):
        return None

    if isinstance(value, str):
        text = " ".join(value.split())
        if not text:
            return None
        if key in _VERBOSE_TEXT_FIELDS:
            return _preview_text(text)
        return text

    return value


def _preview_text(value: str, *, limit: int = 120) -> str:
    if len(value) <= limit:
        return value
    return f"{value[:limit].rstrip()}... ({len(value)} chars)"


def _is_boundary_message(message: str) -> bool:
    normalized = str(message or "").strip().lower()
    if not normalized:
        return False
    return normalized.endswith(_BOUNDARY_MESSAGE_SUFFIXES)


def _ordered_context_items(context: Dict[str, Any]) -> list[tuple[str, Any]]:
    preferred_order = ("request_id", "session_id", "user_id", "org_id", "component")
    ordered: list[tuple[str, Any]] = []
    for key in preferred_order:
        if key in context:
            ordered.append((key, context[key]))
    for key in sorted(context):
        if key not in preferred_order:
            ordered.append((key, context[key]))
    return ordered


def _wrap_context_pairs(
    pairs: list[str], *, initial_indent: str, continuation_indent: str, width: int = 140
) -> list[str]:
    lines: list[str] = []
    current = initial_indent
    for pair in pairs:
        separator = "" if current == initial_indent else " | "
        candidate = f"{current}{separator}{pair}"
        if current != initial_indent and len(candidate) > width:
            lines.append(current)
            current = f"{continuation_indent}{pair}"
        else:
            current = candidate
    if current.strip():
        lines.append(current)
    return lines


class JsonFormatter(logging.Formatter):
    OBSERVABILITY_FIELDS = (
        "request_id",
        "org_id",
        "session_id",
        "user_id",
        "intent",
        "sub_intent",
        "routing_decision",
        "policy_query_mode",
        "selected_nodes",
        "execution_time_ms",
    )

    def __init__(self, *, service_name: str = "enterprise-chatbot", environment: str = "development") -> None:
        super().__init__()
        self.service_name = service_name
        self.environment = environment

    def format(self, record: logging.LogRecord) -> str:
        message, component = _normalize_message(record)
        context = _record_context(record)
        payload: Dict[str, Any] = {
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "service": self.service_name,
            "environment": self.environment,
            "message": message,
        }

        if component:
            context.setdefault("component", component)

        for field in self.OBSERVABILITY_FIELDS:
            value = context.pop(field, None)
            if value is not None:
                payload[field] = value

        if payload.get("execution_time_ms") is None and "latency_ms" in context:
            payload["execution_time_ms"] = context["latency_ms"]

        payload["logger"] = record.name
        if context:
            payload["context"] = context
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)

        serialized = json.dumps(payload, ensure_ascii=False, default=str)
        return f"\n{serialized}" if _is_boundary_message(message) else serialized


class ConsoleFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.now().strftime("%H:%M:%S")
        message, component = _normalize_message(record)
        context = _record_context(record)

        if component and "component" not in context:
            context["component"] = component

        lines = [
            f"{timestamp} | {record.levelname:<7} | {record.name:<44} | {message}"
        ]
        if context:
            pairs = [f"{key}={value}" for key, value in _ordered_context_items(context)]
            lines.extend(
                _wrap_context_pairs(
                    pairs,
                    initial_indent=" " * 12 + "Details : ",
                    continuation_indent=" " * 22,
                )
            )
        if record.exc_info:
            lines.append(self.formatException(record.exc_info))
        rendered = "\n".join(lines) + "\n"
        return f"\n{rendered}" if _is_boundary_message(message) else rendered


class RequestContextFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "request_id"):
            request_id = current_request_id()
            if request_id:
                record.request_id = request_id
        return True


def setup_logging(level: Optional[str] = None, use_json: Optional[bool] = None) -> None:
    settings = get_settings()
    cfg = settings.config.get("logging", {})

    resolved_level = (level or settings.log_level or cfg.get("level", "INFO")).upper()
    resolved_log_format = (os.getenv("LOG_FORMAT") or settings.log_format or "text").lower()
    resolved_json = (
        resolved_log_format == "json"
        if resolved_log_format in {"json", "text", "plain", "console"}
        else bool(use_json)
        if use_json is not None
        else False
    )

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(resolved_level)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(resolved_level)
    handler.setFormatter(
        JsonFormatter(service_name=settings.service_name, environment=settings.environment)
        if resolved_json
        else ConsoleFormatter()
    )
    handler.addFilter(RequestContextFilter())
    root.addHandler(handler)

    for noisy in (
        "uvicorn.access",
        "httpx",
        "httpcore",
        "chromadb",
        "pdfminer",
        "pdfminer.psparser",
        "pdfminer.pdfinterp",
        "pdfminer.cmapdb",
        "pdfplumber",
        "azure",
        "azure.core",
        "urllib3",
        "watchfiles",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    SKIP_PATHS = {"/health", "/metrics", "/favicon.ico"}

    def __init__(self, app, skip_paths: Optional[set] = None):
        super().__init__(app)
        self._logger = logging.getLogger("app.http")
        self._skip = skip_paths or self.SKIP_PATHS

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        request_id = getattr(request.state, "request_id", None) or request.headers.get("x-request-id") or generate_request_id()
        if not getattr(request.state, "request_id", None):
            request.state.request_id = request_id
        if current_request_id() != request_id:
            token = bind_request_id(request_id)
        else:
            token = None

        start = time.perf_counter()
        try:
            with track_active_request():
                response: Response = await call_next(request)
        except Exception:
            latency_ms = int((time.perf_counter() - start) * 1000)
            if token is not None:
                reset_request_id(token)
            raise
        latency_ms = int((time.perf_counter() - start) * 1000)
        if token is not None:
            reset_request_id(token)

        response.headers["x-request-id"] = request_id
        response.headers["x-response-time-ms"] = str(latency_ms)
        observe_request(request.method, request.url.path, response.status_code)

        if request.url.path not in self._skip:
            log_fn = self._logger.warning if response.status_code >= 400 else self._logger.info
            log_fn(
                "http_request",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "endpoint": request.url.path,
                    "status_code": response.status_code,
                    "latency_ms": latency_ms,
                },
            )

        return response
