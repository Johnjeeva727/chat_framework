from __future__ import annotations

from app.core.settings import get_settings
import app.core.metrics as metrics


def test_extended_metrics_include_structured_counters_and_gauges(monkeypatch):
    if not metrics._METRICS_AVAILABLE:
        return

    monkeypatch.setenv("ENABLE_METRICS", "true")
    monkeypatch.setenv("METRICS_ENABLED", "false")
    get_settings.cache_clear()
    try:
        with metrics.track_active_request():
            metrics.observe_structured_analytics(
                "group_summary",
                success=False,
                exact=False,
                fallback_reason="insufficient_rows",
            )
        payload, _ = metrics.render_metrics()
    finally:
        get_settings.cache_clear()

    text = payload.decode("utf-8")
    assert "chatbot_structured_failure_total" in text
    assert "chatbot_structured_fallback_reason_total" in text
    assert "chatbot_active_requests" in text


def test_last_success_timestamp_is_set_for_successful_structured_execution(monkeypatch):
    if not metrics._METRICS_AVAILABLE:
        return

    monkeypatch.setenv("ENABLE_METRICS", "true")
    get_settings.cache_clear()
    try:
        metrics.observe_structured_analytics("lookup", success=True, exact=True)
        payload, _ = metrics.render_metrics()
    finally:
        get_settings.cache_clear()

    assert "chatbot_last_success_timestamp" in payload.decode("utf-8")
