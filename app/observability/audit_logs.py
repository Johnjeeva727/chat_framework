from __future__ import annotations

import asyncio
import gzip
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import aiofiles
except Exception:  # pragma: no cover - optional dependency fallback
    aiofiles = None
from pydantic import BaseModel, Field

from app.core.masking import mask_sensitive_value
from app.core.settings import get_settings

logger = logging.getLogger("app.audit")


def _text_preview(value: Any, *, limit: int = 120) -> str | None:
    text = " ".join(str(value or "").split())
    if not text:
        return None
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}... ({len(text)} chars)"


def _payload_summary(payload: Dict[str, Any]) -> Dict[str, Any]:
    request_payload = payload.get("request") or {}
    response_payload = payload.get("response") or {}
    metadata = payload.get("metadata") or {}

    response_text = (
        response_payload.get("response_text")
        or response_payload.get("response")
        or response_payload.get("answer")
    )
    citations = response_payload.get("citations") or []
    sources = response_payload.get("sources") or []

    return {
        "status": metadata.get("status"),
        "session_id": request_payload.get("session_id"),
        "user_id": request_payload.get("user_id"),
        "org_id": request_payload.get("org_id"),
        "request_preview": _text_preview(request_payload.get("message")),
        "response_preview": _text_preview(response_text),
        "citation_count": len(citations) if isinstance(citations, list) else None,
        "source_count": len(sources) if isinstance(sources, list) else None,
        "duration_ms": payload.get("duration_ms"),
    }


class AuditEvent(BaseModel):
    event_type: str
    request_id: str
    recorded_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_ms: Optional[float] = None
    request: Dict[str, Any] = Field(default_factory=dict)
    response: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class AuditLogger:
    def __init__(self) -> None:
        self._settings = get_settings()
        self._lock = asyncio.Lock()
        self._compression = (self._settings.audit_log_compression or "none").lower()
        self._enabled = bool(self._settings.audit_logging_enabled)
        self._path = Path(self._settings.audit_log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    async def log_event(self, event: AuditEvent) -> None:
        payload = mask_sensitive_value(
            event.model_dump(exclude_none=True),
            key="audit_event",
        )
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

        logger.info(
            "audit_event",
            extra={
                "event_type": payload.get("event_type"),
                "request_id": payload.get("request_id"),
                "audit_summary": _payload_summary(payload),
            },
        )

        if not self._enabled:
            return

        async with self._lock:
            if self._compression == "gzip":
                await self._append_gzip(serialized)
            else:
                await self._append_text(serialized)

    async def log_chat_exchange(
        self,
        *,
        request_id: str,
        started_at: datetime,
        completed_at: datetime,
        request_payload: Dict[str, Any],
        response_payload: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> None:
        await self.log_event(
            AuditEvent(
                event_type="chat_exchange",
                request_id=request_id,
                recorded_at=datetime.now(timezone.utc).isoformat(),
                started_at=started_at.isoformat(),
                completed_at=completed_at.isoformat(),
                duration_ms=(completed_at - started_at).total_seconds() * 1000.0,
                request=request_payload,
                response=response_payload,
                metadata=metadata,
            )
        )

    async def _append_text(self, serialized: str) -> None:
        if aiofiles is None:
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(serialized)
                handle.write("\n")
            return
        async with aiofiles.open(self._path, "a", encoding="utf-8") as handle:
            await handle.write(serialized)
            await handle.write("\n")

    async def _append_gzip(self, serialized: str) -> None:
        gzip_path = (
            self._path
            if self._path.suffix == ".gz"
            else self._path.with_suffix(f"{self._path.suffix}.gz")
        )
        payload = gzip.compress(f"{serialized}\n".encode("utf-8"))
        if aiofiles is None:
            with gzip_path.open("ab") as handle:
                handle.write(payload)
            return
        async with aiofiles.open(gzip_path, "ab") as handle:
            await handle.write(payload)


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
