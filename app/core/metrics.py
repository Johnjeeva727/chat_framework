from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

from app.core.settings import get_settings

try:  # pragma: no cover - exercised when prometheus_client is installed
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
except Exception:  # pragma: no cover - keeps observability optional
    CONTENT_TYPE_LATEST = "text/plain; version=0.0.4; charset=utf-8"
    Counter = None
    Gauge = None
    Histogram = None
    generate_latest = None


_METRICS_AVAILABLE = all(
    dependency is not None
    for dependency in (Counter, Gauge, Histogram, generate_latest)
)


def metrics_enabled() -> bool:
    settings = get_settings()
    return bool(settings.enable_metrics and _METRICS_AVAILABLE)


if _METRICS_AVAILABLE:
    REQUESTS_TOTAL = Counter(
        "chatbot_requests_total",
        "Total HTTP requests handled by the chatbot API.",
        ("method", "endpoint", "status_code"),
    )
    COMPONENT_LATENCY_SECONDS = Histogram(
        "chatbot_component_latency_seconds",
        "Latency by chatbot component.",
        ("component",),
    )
    ROUTING_DECISIONS_TOTAL = Counter(
        "chatbot_routing_decisions_total",
        "Routing arbitration decisions.",
        ("routing_decision", "override_reason"),
    )
    POLICY_MODE_TOTAL = Counter(
        "chatbot_policy_mode_total",
        "Policy query mode selections.",
        ("mode", "operation"),
    )
    STRUCTURED_ANALYTICS_TOTAL = Counter(
        "chatbot_structured_analytics_total",
        "Structured analytics executions.",
        ("operation", "success", "exact"),
    )
    STRUCTURED_FALLBACK_REASON_TOTAL = Counter(
        "chatbot_structured_fallback_reason_total",
        "Structured analytics fallback reasons.",
        ("reason",),
    )
    STRUCTURED_SUCCESS_TOTAL = Counter(
        "chatbot_structured_success_total",
        "Successful structured analytics executions.",
        ("operation", "exact"),
    )
    STRUCTURED_FAILURE_TOTAL = Counter(
        "chatbot_structured_failure_total",
        "Failed structured analytics executions.",
        ("operation", "reason"),
    )
    RAG_EXECUTIONS_TOTAL = Counter(
        "chatbot_rag_executions_total",
        "RAG executions by answer and cache status.",
        ("has_answer", "cache_hit"),
    )
    TOOL_EXECUTIONS_TOTAL = Counter(
        "chatbot_tool_executions_total",
        "Tool result observations by tool name.",
        ("tool",),
    )
    CACHE_EVENTS_TOTAL = Counter(
        "chatbot_cache_events_total",
        "Cache events by cache name and event type.",
        ("cache", "event"),
    )
    FALLBACKS_TOTAL = Counter(
        "chatbot_fallbacks_total",
        "Fallback observations by reason.",
        ("reason",),
    )
    ACTIVE_REQUESTS = Gauge(
        "chatbot_active_requests",
        "Requests currently being handled.",
    )
    LAST_SUCCESS_TIMESTAMP = Gauge(
        "chatbot_last_success_timestamp",
        "Unix timestamp of the last successful observed request or operation.",
    )
else:
    REQUESTS_TOTAL = None
    COMPONENT_LATENCY_SECONDS = None
    ROUTING_DECISIONS_TOTAL = None
    POLICY_MODE_TOTAL = None
    STRUCTURED_ANALYTICS_TOTAL = None
    STRUCTURED_FALLBACK_REASON_TOTAL = None
    STRUCTURED_SUCCESS_TOTAL = None
    STRUCTURED_FAILURE_TOTAL = None
    RAG_EXECUTIONS_TOTAL = None
    TOOL_EXECUTIONS_TOTAL = None
    CACHE_EVENTS_TOTAL = None
    FALLBACKS_TOTAL = None
    ACTIVE_REQUESTS = None
    LAST_SUCCESS_TIMESTAMP = None


def observe_request(method: str, endpoint: str, status_code: int) -> None:
    if metrics_enabled() and REQUESTS_TOTAL is not None:
        REQUESTS_TOTAL.labels(method, endpoint, str(status_code)).inc()
        if int(status_code) < 500:
            _set_last_success_timestamp()


def observe_routing_decision(routing_decision: str, override_reason: str | None = None) -> None:
    if metrics_enabled() and ROUTING_DECISIONS_TOTAL is not None:
        ROUTING_DECISIONS_TOTAL.labels(routing_decision or "unknown", override_reason or "none").inc()


def observe_policy_mode(mode: str, operation: str | None = None) -> None:
    if metrics_enabled() and POLICY_MODE_TOTAL is not None:
        POLICY_MODE_TOTAL.labels(mode or "unknown", operation or "none").inc()


def observe_structured_analytics(
    operation: str | None,
    success: bool,
    exact: bool,
    fallback_reason: str | None = None,
) -> None:
    if not metrics_enabled():
        return
    if STRUCTURED_ANALYTICS_TOTAL is not None:
        STRUCTURED_ANALYTICS_TOTAL.labels(
            operation or "none",
            str(bool(success)).lower(),
            str(bool(exact)).lower(),
        ).inc()
    if success:
        if STRUCTURED_SUCCESS_TOTAL is not None:
            STRUCTURED_SUCCESS_TOTAL.labels(
                operation or "none",
                str(bool(exact)).lower(),
            ).inc()
        _set_last_success_timestamp()
    else:
        if STRUCTURED_FAILURE_TOTAL is not None:
            STRUCTURED_FAILURE_TOTAL.labels(
                operation or "none",
                fallback_reason or "unknown",
            ).inc()
        if fallback_reason and STRUCTURED_FALLBACK_REASON_TOTAL is not None:
            STRUCTURED_FALLBACK_REASON_TOTAL.labels(fallback_reason).inc()


def observe_rag_execution(has_answer: bool, cache_hit: bool) -> None:
    if metrics_enabled() and RAG_EXECUTIONS_TOTAL is not None:
        RAG_EXECUTIONS_TOTAL.labels(str(bool(has_answer)).lower(), str(bool(cache_hit)).lower()).inc()
        if has_answer:
            _set_last_success_timestamp()


def observe_tool_execution(tool: str | None) -> None:
    if metrics_enabled() and TOOL_EXECUTIONS_TOTAL is not None:
        TOOL_EXECUTIONS_TOTAL.labels(tool or "unknown").inc()


def observe_cache_event(cache: str | None, event: str | None) -> None:
    if metrics_enabled() and CACHE_EVENTS_TOTAL is not None:
        CACHE_EVENTS_TOTAL.labels(cache or "unknown", event or "unknown").inc()


def observe_fallback(reason: str | None) -> None:
    if metrics_enabled() and FALLBACKS_TOTAL is not None:
        FALLBACKS_TOTAL.labels(reason or "unknown").inc()


@contextmanager
def measure_latency(component: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        if metrics_enabled() and COMPONENT_LATENCY_SECONDS is not None:
            COMPONENT_LATENCY_SECONDS.labels(component or "unknown").observe(time.perf_counter() - start)


@contextmanager
def track_active_request() -> Iterator[None]:
    if metrics_enabled() and ACTIVE_REQUESTS is not None:
        ACTIVE_REQUESTS.inc()
    try:
        yield
    finally:
        if metrics_enabled() and ACTIVE_REQUESTS is not None:
            ACTIVE_REQUESTS.dec()


def render_metrics() -> tuple[bytes, str]:
    if not metrics_enabled() or generate_latest is None:
        return b"# metrics disabled\n", CONTENT_TYPE_LATEST
    return generate_latest(), CONTENT_TYPE_LATEST


def _set_last_success_timestamp() -> None:
    if metrics_enabled() and LAST_SUCCESS_TIMESTAMP is not None:
        LAST_SUCCESS_TIMESTAMP.set(time.time())
