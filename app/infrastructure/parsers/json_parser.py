from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterable, List

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser

logger = logging.getLogger(__name__)


class JSONParser(BaseParser):
    """Parse JSON and JSONL into retrieval-friendly text blocks."""

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            content_type = (metadata.get("content_type") or "").lower().strip()
            raw = content.decode("utf-8", errors="ignore")

            if content_type == "jsonl":
                blocks: List[ParsedBlock] = []
                full_text: List[str] = []
                for idx, line in enumerate(raw.splitlines(), start=1):
                    if not line.strip():
                        continue
                    try:
                        payload = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = self._to_text(payload)
                    if not text:
                        continue
                    block = ParsedBlock(
                        text=f"Line {idx}: {text}",
                        block_type="jsonl_entry",
                        row_start=idx,
                        row_end=idx,
                    )
                    blocks.append(block)
                    full_text.append(block.text)
                return ParsedDocument(
                    text="\n".join(full_text).strip(),
                    blocks=blocks,
                    parser_name="JSONParser",
                    parse_strategy="jsonl_line_by_line",
                )

            payload = json.loads(raw or "{}")
            blocks = self._build_blocks(payload)
            return ParsedDocument(
                text="\n\n".join(block.text for block in blocks).strip(),
                blocks=blocks,
                parser_name="JSONParser",
                parse_strategy="json_structured",
            )
        except Exception as exc:
            logger.exception("[JSONParser] Failed parsing JSON/JSONL")
            return ParsedDocument(
                text=f"Parser error in JSONParser: {exc}",
                blocks=[],
                parser_name="JSONParser",
                parse_strategy="error",
            )

    def _build_blocks(self, payload: Any) -> List[ParsedBlock]:
        if isinstance(payload, list):
            if payload and all(isinstance(item, dict) for item in payload):
                headers = self._collect_headers(payload)
                lines = [
                    "Sheet: JSON Array",
                    f"Headers: {' | '.join(headers)}",
                ]
                for idx, item in enumerate(payload, start=1):
                    pairs = [f"{key}: {self._to_text(item.get(key))}" for key in headers if item.get(key) is not None]
                    if pairs:
                        lines.append(f"Row {idx}: " + "; ".join(pairs))
                return [ParsedBlock(text="\n".join(lines), block_type="table")]

            blocks: List[ParsedBlock] = []
            for idx, item in enumerate(payload, start=1):
                text = self._to_text(item)
                if text:
                    blocks.append(ParsedBlock(text=f"Item {idx}: {text}", block_type="json_item"))
            return blocks

        text = self._to_text(payload)
        if not text:
            return []
        return [ParsedBlock(text=text, block_type="json_object")]

    def _collect_headers(self, items: Iterable[dict[str, Any]]) -> List[str]:
        headers: List[str] = []
        for item in items:
            for key in item.keys():
                if key not in headers:
                    headers.append(key)
        return headers

    def _to_text(self, value: Any, prefix: str = "") -> str:
        if value is None:
            return ""
        if isinstance(value, (str, int, float, bool)):
            return str(value)
        if isinstance(value, list):
            return "; ".join(part for part in (self._to_text(v, prefix=prefix) for v in value) if part)
        if isinstance(value, dict):
            pairs = []
            for key, item in value.items():
                child = self._to_text(item, prefix=f"{prefix}.{key}" if prefix else key)
                if child:
                    pairs.append(f"{key}: {child}")
            return "; ".join(pairs)
        return str(value)
