from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.core.config_loader import load_yaml_configs
from app.core.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class VersionResolutionResult:
    source: str
    document_key: str
    is_latest: bool
    latest_version: str | None
    latest_effective_date: str | None


class DocumentVersionResolver:
    """
    Resolves the latest document inside each document family.

    Grouping key:
    - document_key (stable family key)

    Ranking order:
    - effective_date
    - version
    - blob_last_modified
    """

    def __init__(self) -> None:
        settings = get_settings()
        rules = load_yaml_configs(settings.metadata_rules_path) or {}
        metadata_cfg = rules.get("metadata", {}) if isinstance(rules, dict) else {}

        self._versioning_cfg = metadata_cfg.get("versioning", {}) or {}
        self._tie_break_order = self._versioning_cfg.get(
            "tie_break_order",
            ["effective_date", "version", "blob_last_modified"],
        )

    def resolve(self, documents: List[Dict[str, Any]]) -> Dict[str, VersionResolutionResult]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}

        for doc in documents:
            metadata = doc.get("metadata", {}) or {}
            source = metadata.get("source")
            document_key = metadata.get("document_key")

            if not source or not document_key:
                logger.warning(
                    "[DocumentVersionResolver] Skipping doc with missing source/document_key: %s",
                    metadata,
                )
                continue

            grouped.setdefault(document_key, []).append(doc)

        resolved: Dict[str, VersionResolutionResult] = {}

        for document_key, docs in grouped.items():
            winner = self._pick_latest(docs)

            latest_version = (winner.get("metadata", {}) or {}).get("version")
            latest_effective_date = (winner.get("metadata", {}) or {}).get("effective_date")

            for doc in docs:
                metadata = doc.get("metadata", {}) or {}
                source = metadata.get("source")
                is_latest = source == (winner.get("metadata", {}) or {}).get("source")

                metadata["is_latest"] = is_latest
                metadata["latest_version_in_family"] = latest_version
                metadata["latest_effective_date_in_family"] = latest_effective_date

                resolved[source] = VersionResolutionResult(
                    source=source,
                    document_key=document_key,
                    is_latest=is_latest,
                    latest_version=latest_version,
                    latest_effective_date=latest_effective_date,
                )

            logger.info(
                "[DocumentVersionResolver] document_key=%s total_docs=%s latest_source=%s latest_version=%s latest_effective_date=%s",
                document_key,
                len(docs),
                (winner.get("metadata", {}) or {}).get("source"),
                latest_version,
                latest_effective_date,
            )

        return resolved

    def _pick_latest(self, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        ranked = sorted(
            docs,
            key=self._sort_key,
            reverse=True,
        )
        return ranked[0]

    def _sort_key(self, doc: Dict[str, Any]) -> tuple:
        metadata = doc.get("metadata", {}) or {}

        effective_date = self._parse_date(metadata.get("effective_date"))
        version_tuple = self._parse_version(metadata.get("version"))
        blob_last_modified = self._parse_datetime(metadata.get("blob_last_modified"))

        return (
            1 if effective_date else 0,
            effective_date or datetime.min.date(),
            1 if version_tuple else 0,
            version_tuple or tuple(),
            blob_last_modified or datetime.min,
        )

    def _parse_date(self, value: Optional[str]):
        if not value:
            return None
        try:
            return datetime.strptime(value, "%Y-%m-%d").date()
        except ValueError:
            return None

    def _parse_datetime(self, value: Optional[str]):
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None

    def _parse_version(self, value: Optional[str]) -> Optional[tuple[int, ...]]:
        if not value:
            return None

        parts = []
        for token in str(value).split("."):
            token = token.strip()
            if token.isdigit():
                parts.append(int(token))
            else:
                return None

        return tuple(parts) if parts else None