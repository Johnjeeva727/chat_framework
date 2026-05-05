from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from typing import Any, Dict, List

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser

logger = logging.getLogger(__name__)


class XMLParser(BaseParser):
    """Parse XML into path-aware key/value text lines."""

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            root = ET.fromstring(content.decode("utf-8", errors="ignore"))
            lines: List[str] = []
            self._walk(root, path=root.tag, output=lines)
            text = "\n".join(lines).strip()

            return ParsedDocument(
                text=text,
                blocks=[ParsedBlock(text=text, block_type="xml_text")] if text else [],
                parser_name="XMLParser",
                parse_strategy="path_aware",
            )
        except Exception as exc:
            logger.exception("[XMLParser] Failed parsing XML")
            return ParsedDocument(
                text=f"Parser error in XMLParser: {exc}",
                blocks=[],
                parser_name="XMLParser",
                parse_strategy="error",
            )

    def _walk(self, node: ET.Element, path: str, output: List[str]) -> None:
        text = (node.text or "").strip()
        if text:
            output.append(f"{path}: {text}")
        for child in list(node):
            child_path = f"{path}.{child.tag}"
            self._walk(child, child_path, output)
