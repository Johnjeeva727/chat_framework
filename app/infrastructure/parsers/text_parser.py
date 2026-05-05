from __future__ import annotations

import logging
import re
from typing import Any, Dict

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser

logger = logging.getLogger(__name__)


class TextParser(BaseParser):
    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            text = content.decode("utf-8", errors="ignore").strip()
            content_type = (metadata.get("content_type") or "").lower().strip()

            if not text:
                return ParsedDocument(
                    text="",
                    blocks=[],
                    parser_name="TextParser",
                    parse_strategy="plain_text",
                )

            if content_type in {"md", "markdown"}:
                return self._parse_markdown(text)

            return self._parse_plain_text(text)
        except Exception as exc:
            logger.exception("[TextParser] Failed parsing text")
            return ParsedDocument(
                text=f"Parser error in TextParser: {exc}",
                blocks=[],
                parser_name="TextParser",
                parse_strategy="error",
            )

    def _parse_markdown(self, text: str) -> ParsedDocument:
        blocks: list[ParsedBlock] = []
        full_text: list[str] = []
        current_title = "Document"
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                current_title = stripped.lstrip("#").strip() or current_title
                continue
            blocks.append(
                ParsedBlock(
                    text=stripped,
                    block_type="markdown_text",
                    section_title=current_title,
                )
            )
            full_text.append(f"{current_title}: {stripped}")
        return ParsedDocument(
            text="\n".join(full_text).strip(),
            blocks=blocks,
            parser_name="TextParser",
            parse_strategy="markdown_section_aware",
        )

    def _parse_plain_text(self, text: str) -> ParsedDocument:
        blocks: list[ParsedBlock] = []
        full_text: list[str] = []
        current_title = "Document"
        current_lines: list[str] = []

        for raw_block in re.split(r"\n\s*\n+", text):
            block_text = raw_block.strip()
            if not block_text:
                continue
            lines = [line.strip() for line in block_text.splitlines() if line.strip()]
            if not lines:
                continue
            first_line = lines[0]
            content_lines = lines
            if self._looks_like_heading(first_line):
                if current_lines:
                    combined = "\n".join(current_lines).strip()
                    blocks.append(
                        ParsedBlock(
                            text=combined,
                            block_type="text",
                            section_title=current_title,
                        )
                    )
                    full_text.append(combined)
                current_title = first_line
                content_lines = lines[1:]
                current_lines = []
                if not content_lines:
                    continue
            current_lines.extend(content_lines)
            combined = "\n".join(current_lines).strip()
            blocks.append(
                ParsedBlock(
                    text=combined,
                    block_type="text",
                    section_title=current_title,
                )
            )
            full_text.append(combined)
            current_lines = []

        if not blocks:
            block = ParsedBlock(
                text=text,
                block_type="text",
                section_title=current_title,
            )
            blocks = [block]
            full_text = [text]

        return ParsedDocument(
            text="\n\n".join(full_text).strip(),
            blocks=blocks,
            parser_name="TextParser",
            parse_strategy="paragraph_section_aware",
        )

    def _looks_like_heading(self, text: str) -> bool:
        clean = re.sub(r"\s+", " ", (text or "").strip())
        if not clean:
            return False
        if re.match(r"^\d+(\.\d+)*\s+[A-Za-z]", clean):
            return True
        words = clean.split()
        if len(words) <= 10 and clean.isupper():
            return True
        if len(words) <= 10 and clean == clean.title():
            return True
        return False
