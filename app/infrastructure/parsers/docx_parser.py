
from __future__ import annotations

import io
import logging
import re
from typing import Any, Dict, List

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser
from app.infrastructure.parsers.table_utils import infer_range_label, normalize_cell

logger = logging.getLogger(__name__)


class DOCXParser(BaseParser):
    """
    Section-aware DOCX parsing with table extraction and list preservation.
    """

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            document = Document(io.BytesIO(content))
            return self._parse_document(document)
        except Exception as exc:
            logger.exception("[DOCXParser] Failed parsing DOCX")
            fallback_text = self._extract_legacy_binary_text(content)
            blocks = []
            if fallback_text:
                blocks.append(
                    ParsedBlock(
                        text=fallback_text,
                        block_type="docx_section",
                        section_title=str(metadata.get("file_name") or metadata.get("source") or "Legacy Document"),
                        extra_metadata={"legacy_binary_fallback": True},
                    )
                )
            return ParsedDocument(
                text=fallback_text or f"Parser error in DOCXParser: {exc}",
                blocks=blocks,
                parser_name="DOCXParser",
                parse_strategy="legacy_text_fallback" if fallback_text else "error",
            )

    def _parse_document(self, document: Any) -> ParsedDocument:
        blocks: List[ParsedBlock] = []
        full_text_parts: List[str] = []

        current_section_title = "Introduction"
        current_lines: List[str] = []

        for item in self._iter_block_items(document):
            if isinstance(item, Paragraph):
                text = (item.text or "").strip()
                if not text:
                    continue

                if self._is_heading(item.style.name if item.style else "", text):
                    if current_lines:
                        block_text = "\n".join(current_lines).strip()
                        if block_text:
                            blocks.append(
                                ParsedBlock(
                                    text=block_text,
                                    block_type="docx_section",
                                    section_title=current_section_title,
                                )
                            )
                            full_text_parts.append(block_text)
                    current_section_title = text
                    current_lines = [f"Section: {text}"]
                else:
                    formatted = self._format_paragraph(item)
                    if formatted:
                        current_lines.append(formatted)
                continue

            if isinstance(item, Table):
                if current_lines:
                    block_text = "\n".join(current_lines).strip()
                    if block_text:
                        blocks.append(
                            ParsedBlock(
                                text=block_text,
                                block_type="docx_section",
                                section_title=current_section_title,
                            )
                        )
                        full_text_parts.append(block_text)
                    current_lines = []

                table_text = self._table_to_text(item, current_section_title)
                if table_text:
                    blocks.append(
                        ParsedBlock(
                            text=table_text,
                            block_type="table",
                            section_title=current_section_title,
                            extra_metadata={"content_block_type": "table", "table_context_preserved": True},
                        )
                    )
                    full_text_parts.append(table_text)

        if current_lines:
            block_text = "\n".join(current_lines).strip()
            if block_text:
                blocks.append(
                    ParsedBlock(
                        text=block_text,
                        block_type="docx_section",
                        section_title=current_section_title,
                    )
                )
                full_text_parts.append(block_text)

        return ParsedDocument(
            text="\n\n".join(full_text_parts).strip(),
            blocks=blocks,
            parser_name="DOCXParser",
            parse_strategy="section_table_aware",
        )

    def _iter_block_items(self, document: Any):
        for child in document.element.body.iterchildren():
            if child.tag.endswith("}p"):
                yield Paragraph(child, document)
            elif child.tag.endswith("}tbl"):
                yield Table(child, document)

    def _format_paragraph(self, paragraph: Paragraph) -> str:
        text = (paragraph.text or "").strip()
        if not text:
            return ""
        style_name = (paragraph.style.name or "").lower() if paragraph.style else ""
        is_list_style = "list" in style_name
        ppr = getattr(paragraph._p, "pPr", None)  # noqa: SLF001
        is_numbered = getattr(ppr, "numPr", None) is not None
        if is_list_style or is_numbered:
            indent_level = 0
            try:
                ilvl = paragraph._p.pPr.numPr.ilvl  # noqa: SLF001
                if ilvl is not None and ilvl.val is not None:
                    indent_level = int(ilvl.val)
            except Exception:
                indent_level = 0
            indent = "  " * max(0, indent_level)
            return f"{indent}- {text}"
        return text

    def _table_to_text(self, table: Table, section_title: str) -> str:
        rows: List[List[str]] = []
        for row in table.rows:
            values = [normalize_cell(cell.text) for cell in row.cells]
            if any(values):
                rows.append(values)

        if len(rows) < 2:
            return ""

        headers = rows[0]
        lines = [
            f"Table: {section_title or 'DOCX Table'}",
            "Headers: " + " | ".join(headers),
        ]
        for idx, row in enumerate(rows[1:], start=1):
            pairs: List[str] = []
            labels: List[str] = []
            for col_idx, value in enumerate(row):
                if not value:
                    continue
                header = headers[col_idx] if col_idx < len(headers) and headers[col_idx] else f"column_{col_idx + 1}"
                pairs.append(f"{header}: {value}")
                label = infer_range_label(value, header)
                if label:
                    labels.append(label)
            if labels:
                pairs.append(f"range_label: {'; '.join(labels)}")
            if pairs:
                lines.append(f"Row {idx}: " + "; ".join(pairs))

        if len(lines) <= 2:
            return ""
        return "\n".join(lines).strip()

    def _is_heading(self, style_name: str, text: str) -> bool:
        style_name = (style_name or "").lower()

        if "heading" in style_name:
            return True

        if re.match(r"^\d+(\.\d+)*\s+[A-Za-z]", text):
            return True

        words = text.split()
        if 1 <= len(words) <= 10 and text == text.title():
            return True

        return False

    def _extract_legacy_binary_text(self, content: bytes) -> str:
        candidates: List[str] = []
        for encoding in ("utf-16-le", "latin-1"):
            try:
                decoded = content.decode(encoding, errors="ignore")
            except Exception:
                continue
            matches = re.findall(r"[A-Za-z0-9][A-Za-z0-9 \t,\.\-_/:\(\)%]{5,}", decoded)
            if matches:
                candidates.extend(match.strip() for match in matches if len(match.strip()) >= 6)
        deduped: List[str] = []
        seen = set()
        for line in candidates:
            normalized = re.sub(r"\s+", " ", line).strip().lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(line.strip())
        return "\n".join(deduped[:200]).strip()
