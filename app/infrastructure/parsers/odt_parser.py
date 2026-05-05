from __future__ import annotations

import io
import logging
from typing import Any, Dict, List

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser

logger = logging.getLogger(__name__)


class ODTParser(BaseParser):
    """Parse ODT documents into section-aware plain text."""

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            from odf.opendocument import load
            from odf.text import H, P
            from odf.teletype import extractText

            doc = load(io.BytesIO(content))
            blocks: List[ParsedBlock] = []
            full_text: List[str] = []
            current_title = "Document"

            for heading in doc.getElementsByType(H):
                value = extractText(heading).strip()
                if value:
                    current_title = value

            for paragraph in doc.getElementsByType(P):
                text = extractText(paragraph).strip()
                if not text:
                    continue
                blocks.append(
                    ParsedBlock(
                        text=text,
                        block_type="odt_paragraph",
                        section_title=current_title,
                    )
                )
                full_text.append(f"{current_title}: {text}")

            return ParsedDocument(
                text="\n".join(full_text).strip(),
                blocks=blocks,
                parser_name="ODTParser",
                parse_strategy="section_aware",
            )
        except Exception as exc:
            logger.exception("[ODTParser] Failed parsing ODT")
            return ParsedDocument(
                text=f"Parser error in ODTParser: {exc}",
                blocks=[],
                parser_name="ODTParser",
                parse_strategy="error",
            )
