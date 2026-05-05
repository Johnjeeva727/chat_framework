from __future__ import annotations

import logging
from typing import Any, Dict, List

from bs4 import BeautifulSoup

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser

logger = logging.getLogger(__name__)


class HTMLParser(BaseParser):
    """Parse HTML/HTM into section-aware text blocks."""

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            text = content.decode("utf-8", errors="ignore")
            soup = BeautifulSoup(text, "html.parser")

            blocks: List[ParsedBlock] = []
            full_text_parts: List[str] = []
            current_title = "Document"

            for element in soup.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
                raw = element.get_text(" ", strip=True)
                if not raw:
                    continue
                tag = (element.name or "").lower()
                if tag.startswith("h"):
                    current_title = raw
                    continue

                body = raw if tag != "li" else f"- {raw}"
                blocks.append(
                    ParsedBlock(
                        text=body,
                        block_type="html_text",
                        section_title=current_title,
                    )
                )
                full_text_parts.append(f"{current_title}: {body}")

            return ParsedDocument(
                text="\n".join(full_text_parts).strip(),
                blocks=blocks,
                parser_name="HTMLParser",
                parse_strategy="section_aware",
            )
        except Exception as exc:
            logger.exception("[HTMLParser] Failed parsing HTML")
            return ParsedDocument(
                text=f"Parser error in HTMLParser: {exc}",
                blocks=[],
                parser_name="HTMLParser",
                parse_strategy="error",
            )
