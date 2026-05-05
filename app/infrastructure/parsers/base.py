from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict

from app.domain.rag.document_models import ParsedDocument


class BaseParser(ABC):
    @abstractmethod
    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        raise NotImplementedError

    def _resolve_extension(self, metadata: Dict[str, Any]) -> str:
        from app.infrastructure.parsers.parser_factory import CONTENT_TYPE_MAP, MIME_TO_CONTENT_TYPE

        raw = str(metadata.get("content_type") or "").strip().lower()
        if ";" in raw:
            raw = raw.split(";", 1)[0].strip()

        normalized = MIME_TO_CONTENT_TYPE.get(raw, raw)
        if normalized in CONTENT_TYPE_MAP:
            return normalized

        source = str(metadata.get("file_name") or metadata.get("source") or "").strip().lower()
        if "." in source:
            suffix = source.rsplit(".", 1)[-1]
            if suffix in CONTENT_TYPE_MAP:
                return suffix

        return ""
