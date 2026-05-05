from __future__ import annotations

import logging
from email import policy
from email.parser import BytesParser
from typing import Any, Dict, List

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser

logger = logging.getLogger(__name__)


class EMLParser(BaseParser):
    """Parse .eml email files into structured metadata + body text."""

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            message = BytesParser(policy=policy.default).parsebytes(content)

            headers = [
                f"Subject: {(message.get('Subject') or '').strip()}",
                f"From: {(message.get('From') or '').strip()}",
                f"Date: {(message.get('Date') or '').strip()}",
            ]

            body = self._extract_body(message).strip()
            blocks: List[ParsedBlock] = [
                ParsedBlock(text="\n".join(headers).strip(), block_type="eml_headers")
            ]
            full_text = ["\n".join(headers).strip()]

            if body:
                blocks.append(ParsedBlock(text=body, block_type="eml_body", section_title="Body"))
                full_text.append(body)

            return ParsedDocument(
                text="\n\n".join(full_text).strip(),
                blocks=blocks,
                parser_name="EMLParser",
                parse_strategy="email_structured",
            )
        except Exception as exc:
            logger.exception("[EMLParser] Failed parsing EML")
            return ParsedDocument(
                text=f"Parser error in EMLParser: {exc}",
                blocks=[],
                parser_name="EMLParser",
                parse_strategy="error",
            )

    def _extract_body(self, message: Any) -> str:
        if message.is_multipart():
            parts: List[str] = []
            for part in message.walk():
                if part.get_content_type() == "text/plain":
                    parts.append(part.get_content().strip())
            return "\n".join(part for part in parts if part)
        return str(message.get_content() or "")
