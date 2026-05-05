from __future__ import annotations

import json
import logging

from app.core.logging import JsonFormatter, RequestContextFilter, _request_id_ctx_var


def test_json_formatter_masks_sensitive_context_values():
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="user event",
        args=(),
        exc_info=None,
    )
    record.user_id = "EMP123456"
    record.request_id = "req-123"

    payload = json.loads(JsonFormatter().format(record))

    assert payload["message"] == "user event"
    assert payload["service"] == "enterprise-chatbot"
    assert payload["environment"] == "development"
    assert payload["request_id"] == "req-123"
    assert payload["user_id"] != "EMP123456"
    assert "***" in payload["user_id"]
    assert "timestamp" in payload


def test_request_context_filter_adds_request_id_from_contextvar():
    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="hello",
        args=(),
        exc_info=None,
    )

    token = _request_id_ctx_var.set("req-from-context")
    try:
        assert RequestContextFilter().filter(record) is True
    finally:
        _request_id_ctx_var.reset(token)

    assert record.request_id == "req-from-context"
