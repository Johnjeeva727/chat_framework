from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

from pydantic import BaseModel, Field

from app.core.config_loader import load_yaml_configs
from app.core.settings import get_settings
from app.infrastructure.llm.base import BaseLLM
from app.infrastructure.llm.model_factory import get_llm

logger = logging.getLogger(__name__)


class MetadataExtractionInput(BaseModel):
    text: str = ""
    source: Optional[str] = None
    document_type: Optional[str] = None
    blob_name: Optional[str] = None
    blob_metadata: Dict[str, Any] = Field(default_factory=dict)
    content_type: Optional[str] = None

    @property
    def resolved_source(self) -> str:
        return self.source or self.blob_name or ""


class MetadataExtractor:
    def __init__(self, llm: BaseLLM | None = None) -> None:
        self._llm = llm or get_llm()
        settings = get_settings()
        rules = load_yaml_configs(settings.metadata_rules_path) or {}
        metadata_cfg = rules.get("metadata", {}) if isinstance(rules, dict) else {}
        self._valid_values = metadata_cfg.get("valid_values", {}) or {}

    def extract(
        self,
        payload: MetadataExtractionInput | str,
        filename: str | None = None,
    ) -> dict[str, Any]:
        if isinstance(payload, MetadataExtractionInput):
            return self._extract_from_input(payload)
        return self._extract_from_input(
            MetadataExtractionInput(
                text=str(payload or ""),
                source=filename,
            )
        )

    async def extract_async(self, document_text: str, filename: str) -> dict[str, Any]:
        deterministic = self.extract(
            MetadataExtractionInput(
                text=document_text,
                source=filename,
            )
        )
        settings = get_settings()
        if not settings.azure_openai_endpoint or not settings.azure_openai_api_key:
            return deterministic
        try:
            response = await self._llm.generate_chat(
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a document classifier for an enterprise HR/IT policy system. "
                            "Extract metadata from this document. Return ONLY valid JSON."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "document_text": (document_text or "")[:2000],
                                "filename": filename,
                                "valid_values": self._valid_values,
                                "return_schema": {
                                    "policy_type": "string|null",
                                    "country": "string|null",
                                    "department": "string|null",
                                    "region": "string|null",
                                    "version": "string|null",
                                    "effective_date": "YYYY-MM-DD|null",
                                },
                            }
                        ),
                    },
                ],
                response_format={"type": "json_object"},
            )
            payload = json.loads(response)
        except Exception:
            logger.warning("metadata_extraction_failed", extra={"source_document": filename}, exc_info=True)
            return deterministic

        if not isinstance(payload, dict):
            return deterministic

        result: Dict[str, Any] = dict(deterministic)
        for dimension in ("policy_type", "country", "department", "region"):
            value = payload.get(dimension)
            if isinstance(value, str) and value in set(self._valid_values.get(dimension, [])):
                result[dimension] = value

        for field in ("version", "effective_date"):
            value = payload.get(field)
            if isinstance(value, str) and value.strip():
                result[field] = value.strip()

        return result

    def _extract_from_input(self, payload: MetadataExtractionInput) -> dict[str, Any]:
        source = payload.resolved_source
        file_name = Path(source).name if source else ""
        normalized_name = self._normalize_document_name(file_name or source or "")
        document_key = self._build_document_key(normalized_name)

        result: Dict[str, Any] = {
            "document_key": document_key,
        }

        version = self._extract_version(file_name)
        if version:
            result["version"] = version

        effective_date = self._extract_effective_date(file_name)
        if effective_date:
            result["effective_date"] = effective_date

        if payload.content_type:
            result["content_type"] = payload.content_type

        return result

    def _normalize_document_name(self, name: str) -> str:
        text = (name or "").strip().lower()
        text = re.sub(r"\.[a-z0-9]+$", "", text)
        text = re.sub(r"\b(spanish|french|german|italian|portuguese|english|hindi)\b", "", text)
        text = re.sub(r"_v\s*\d+(?:\.\d+)?", "", text)
        text = re.sub(r"[_\-\s]*\d{1,2}-[a-z]{3}-\d{4}", "", text)
        text = re.sub(r"\b\d{1,2}-[a-z]{3}-\d{4}\b", "", text)
        text = re.sub(r"[^a-z0-9]+", "_", text)
        return re.sub(r"_+", "_", text).strip("_")

    def _build_document_key(self, normalized_name: str) -> str:
        if not normalized_name:
            return "unknown_document"
        return normalized_name

    def _extract_version(self, name: str) -> str | None:
        match = re.search(r"_v\s*(\d+(?:\.\d+)?)", name or "", re.IGNORECASE)
        if match:
            return f"v{match.group(1)}"
        return None

    def _extract_effective_date(self, name: str) -> str | None:
        match = re.search(r"(\d{1,2})-([A-Za-z]{3})-(\d{4})", name or "")
        if not match:
            return None
        day, month, year = match.groups()
        month_map = {
            "jan": "01",
            "feb": "02",
            "mar": "03",
            "apr": "04",
            "may": "05",
            "jun": "06",
            "jul": "07",
            "aug": "08",
            "sep": "09",
            "oct": "10",
            "nov": "11",
            "dec": "12",
        }
        month_num = month_map.get(month.lower())
        if not month_num:
            return None
        return f"{year}-{month_num}-{int(day):02d}"
