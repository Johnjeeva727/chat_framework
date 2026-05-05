from __future__ import annotations

import gzip
import json

import pytest

from app.core.settings import get_settings
from app.observability.audit_logs import AuditEvent, AuditLogger


@pytest.mark.asyncio
async def test_audit_logger_writes_gzip_jsonl(tmp_path):
    settings = get_settings()
    original_path = settings.audit_log_path
    original_compression = settings.audit_log_compression
    original_enabled = settings.audit_logging_enabled

    try:
        settings.audit_log_path = str(tmp_path / "chat_audit.jsonl")
        settings.audit_log_compression = "gzip"
        settings.audit_logging_enabled = True

        logger = AuditLogger()
        await logger.log_event(
            AuditEvent(
                event_type="chat_exchange",
                request_id="req-1",
                recorded_at="2026-04-21T00:00:00+00:00",
                request={"message": "Hello"},
                response={"answer": "Hi"},
                metadata={"status": "success"},
            )
        )

        gzip_path = tmp_path / "chat_audit.jsonl.gz"
        assert gzip_path.exists()
        payload = gzip.decompress(gzip_path.read_bytes()).decode("utf-8").strip()
        parsed = json.loads(payload)
        assert parsed["request_id"] == "req-1"
        assert parsed["metadata"]["status"] == "success"
    finally:
        settings.audit_log_path = original_path
        settings.audit_log_compression = original_compression
        settings.audit_logging_enabled = original_enabled
