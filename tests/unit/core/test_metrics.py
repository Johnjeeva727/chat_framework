from __future__ import annotations

from app.core.settings import get_settings
import app.core.metrics as metrics


def test_metrics_disabled_by_default(monkeypatch):
    monkeypatch.setenv("ENABLE_METRICS", "false")
    monkeypatch.setenv("METRICS_ENABLED", "false")
    get_settings.cache_clear()
    try:
        payload, content_type = metrics.render_metrics()
    finally:
        get_settings.cache_clear()

    assert b"metrics disabled" in payload
    assert "text/plain" in content_type


def test_metrics_observers_are_noop_safe_when_disabled(monkeypatch):
    monkeypatch.setenv("ENABLE_METRICS", "false")
    monkeypatch.setenv("METRICS_ENABLED", "false")
    get_settings.cache_clear()
    try:
        metrics.observe_request("GET", "/health", 200)
        metrics.observe_routing_decision("policy_guidance", "none")
        metrics.observe_policy_mode("semantic_retrieval", None)
        metrics.observe_structured_analytics("lookup", success=True, exact=True)
        metrics.observe_rag_execution(has_answer=True, cache_hit=False)
        metrics.observe_tool_execution("policy_rag_search")
        metrics.observe_cache_event("org", "hit")
        metrics.observe_fallback("no_answer_fallback")
    finally:
        get_settings.cache_clear()
