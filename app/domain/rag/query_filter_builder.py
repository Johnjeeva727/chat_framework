from __future__ import annotations

import json
import logging
from typing import Any, Dict, Optional

from app.core.config_loader import load_yaml_configs
from app.core.settings import get_settings
from app.infrastructure.llm.base import BaseLLM

logger = logging.getLogger(__name__)

TABULAR_QUERY_TERMS = {
    "allowance",
    "band",
    "column",
    "grade",
    "limit",
    "rate",
    "row",
    "schedule",
    "slab",
    "table",
    "tier",
}
TABLE_BLOCK_TYPES = ("xlsx_row", "csv_row", "table", "xlsx_table", "csv_table")


class QueryFilterBuilder:
    """
    Builds Chroma-compatible metadata filters from the user query.
    Uses LLM classification against config-defined valid values.
    """

    def __init__(self, llm: BaseLLM | None = None) -> None:
        self._llm = llm
        settings = get_settings()
        rules = load_yaml_configs(settings.metadata_rules_path) or {}
        metadata_cfg = rules.get("metadata", {}) if isinstance(rules, dict) else {}
        self._valid_values = metadata_cfg.get("valid_values", {}) or {}
        self._retrieval_cfg = metadata_cfg.get("retrieval", {}) or {}

    async def build(self, query: str) -> Optional[Dict[str, Any]]:
        normalized_query = " ".join((query or "").strip().split())
        if not normalized_query:
            return None
        if self._llm is None:
            return None

        inferred: Dict[str, Any] = await self._infer_with_llm(normalized_query)

        # Remove null/empty values produced by model classification.
        inferred = {
            key: value
            for key, value in inferred.items()
            if value is not None and value != ""
        }

        always_apply = self._retrieval_cfg.get("always_apply", {}) or {}
        for key, value in always_apply.items():
            inferred[key] = value

        if not inferred:
            return None

        chroma_filter = self._to_chroma_filter(inferred)

        logger.info(
            "[QueryFilterBuilder] Query=%s inferred=%s filter=%s",
            query,
            inferred,
            chroma_filter,
        )
        return chroma_filter

    @classmethod
    def detects_tabular_query(cls, query: str) -> bool:
        normalized = " ".join((query or "").strip().lower().split())
        if not normalized:
            return False
        return any(term in normalized for term in TABULAR_QUERY_TERMS)

    @classmethod
    def table_block_types(cls) -> tuple[str, ...]:
        return TABLE_BLOCK_TYPES

    async def _infer_with_llm(self, query: str) -> Dict[str, Any]:
        try:
            response = await self._llm.generate_chat(  # type: ignore[union-attr]
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Extract metadata filters from this search query for an enterprise "
                            "policy document system. Return ONLY valid JSON."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Query: {query}\n"
                            f"Valid values: {json.dumps(self._valid_values)}\n"
                            'Return JSON: {"policy_type": "...", "country": "...", "region": "...", "department": "..."}\n'
                            "Use null for dimensions not mentioned in the query."
                        ),
                    },
                ],
                response_format={"type": "json_object"},
                temperature_override=0.0,
            )
        except Exception:
            logger.warning(
                "query_filter_builder_llm_failed",
                extra={"query": query},
                exc_info=True,
            )
            return {}

        try:
            payload = json.loads(response)  # type: ignore[arg-type]
            if not isinstance(payload, dict):
                return {}
            cleaned: Dict[str, Any] = {}
            for key in ("policy_type", "country", "region", "department"):
                value = payload.get(key)
                if value is None:
                    cleaned[key] = None
                    continue
                if not isinstance(value, str):
                    continue
                normalized = value.strip().lower()
                if normalized in set(self._valid_values.get(key, [])):
                    cleaned[key] = normalized
            return cleaned
        except Exception:
            logger.warning(
                "query_filter_builder_invalid_json",
                extra={"query": query},
                exc_info=True,
            )
            return {}

    def minimum_filtered_results(self) -> int:
        value = self._retrieval_cfg.get("minimum_filtered_results", 2)
        try:
            return max(1, int(value))
        except Exception:
            return 2

    def _to_chroma_filter(self, inferred: Dict[str, Any]) -> Dict[str, Any]:
        conditions = []

        for key, value in inferred.items():
            if value is None:
                continue
            conditions.append({key: {"$eq": value}})

        if not conditions:
            return {}

        if len(conditions) == 1:
            return conditions[0]

        return {"$and": conditions}
