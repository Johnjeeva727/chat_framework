from __future__ import annotations

import io
import logging
import re
from typing import Any, Dict, List

from pptx import Presentation

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser

logger = logging.getLogger(__name__)


class PPTParser(BaseParser):
    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            presentation = Presentation(io.BytesIO(content))
            return self._parse_presentation(presentation)
        except Exception as exc:
            logger.exception("[PPTParser] Failed parsing PPT/PPTX")
            fallback_text = self._extract_legacy_binary_text(content)
            blocks = []
            if fallback_text:
                blocks.append(
                    ParsedBlock(
                        text=fallback_text,
                        block_type="ppt_slide",
                        section_title=str(metadata.get("file_name") or metadata.get("source") or "Legacy Presentation"),
                        extra_metadata={"content_block_type": "ppt_slide", "legacy_binary_fallback": True},
                    )
                )
            return ParsedDocument(
                text=fallback_text or f"Parser error in PPTParser: {exc}",
                blocks=blocks,
                parser_name="PPTParser",
                parse_strategy="legacy_text_fallback" if fallback_text else "error",
            )

    def _parse_presentation(self, presentation: Presentation) -> ParsedDocument:
        blocks: List[ParsedBlock] = []
        full_text_parts: List[str] = []

        for slide_index, slide in enumerate(presentation.slides, start=1):
            slide_lines: List[str] = []
            title: str | None = None
            notes_text = self._extract_notes(slide)

            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False):
                    text_lines = self._extract_text_frame_lines(shape)
                    if text_lines:
                        if title is None:
                            title = text_lines[0].replace("Title: ", "")[:120]
                        slide_lines.extend(text_lines)

                if getattr(shape, "has_table", False):
                    slide_lines.extend(self._extract_table_lines(shape))

                if getattr(shape, "has_chart", False):
                    slide_lines.extend(self._extract_chart_lines(shape))

                alt_text = str(getattr(shape, "alternative_text", "") or "").strip()
                if alt_text:
                    slide_lines.append(f"Alt text: {alt_text}")

            deduped_slide_lines = self._dedupe_lines(slide_lines)
            if notes_text:
                deduped_slide_lines.append(f"Notes: {notes_text}")

            slide_text = "\n".join(deduped_slide_lines).strip()
            if not slide_text:
                continue

            section_title = f"Slide {slide_index}: {title or f'Slide {slide_index}'}"
            blocks.append(
                ParsedBlock(
                    text=slide_text,
                    block_type="ppt_slide",
                    page_number=slide_index,
                    section_title=section_title,
                    extra_metadata={"content_block_type": "ppt_slide", "table_context_preserved": True},
                )
            )
            full_text_parts.append(f"[{section_title}]\n{slide_text}")

            if notes_text:
                blocks.append(
                    ParsedBlock(
                        text=notes_text,
                        block_type="ppt_notes",
                        page_number=slide_index,
                        section_title=f"{section_title} Notes",
                        extra_metadata={"content_block_type": "ppt_notes"},
                    )
                )

        return ParsedDocument(
            text="\n\n".join(full_text_parts).strip(),
            blocks=blocks,
            parser_name="PPTParser",
            parse_strategy="slide_aware",
        )

    def _extract_text_frame_lines(self, shape: Any) -> List[str]:
        lines: List[str] = []
        paragraphs = getattr(getattr(shape, "text_frame", None), "paragraphs", []) or []
        for index, paragraph in enumerate(paragraphs):
            text = str(getattr(paragraph, "text", "") or "").strip()
            if not text:
                continue
            if index == 0 and not lines:
                lines.append(f"Title: {text}")
                continue
            indent = "  " * int(getattr(paragraph, "level", 0) or 0)
            prefix = "-" if indent else "Bullet:"
            if prefix == "-":
                lines.append(f"{indent}- {text}")
            else:
                lines.append(f"{prefix} {text}")
        return lines

    def _extract_table_lines(self, shape: Any) -> List[str]:
        rows = []
        for row in shape.table.rows:
            values = [
                cell.text.strip()
                for cell in row.cells
                if cell.text and cell.text.strip()
            ]
            if values:
                rows.append(values)
        if len(rows) < 2:
            return []

        headers = rows[0]
        lines = [f"Headers: {' | '.join(headers)}"]
        for row_index, row in enumerate(rows[1:], start=1):
            pairs = [
                f"{headers[col_idx] if col_idx < len(headers) and headers[col_idx] else f'column_{col_idx + 1}'}: {value}"
                for col_idx, value in enumerate(row)
                if value
            ]
            if pairs:
                lines.append(f"Row {row_index}: " + "; ".join(pairs))
        return lines

    def _extract_chart_lines(self, shape: Any) -> List[str]:
        lines: List[str] = []
        try:
            chart = shape.chart
            for series in chart.series:
                name = str(getattr(series, "name", "") or "").strip()
                if name:
                    lines.append(f"Chart series: {name}")

            plot = chart.plots[0] if chart.plots else None
            if plot is not None and getattr(plot, "categories", None) is not None:
                labels = []
                for category in plot.categories:
                    label = str(getattr(category, "label", "") or "").strip()
                    if label:
                        labels.append(label)
                if labels:
                    lines.append("Chart categories: " + " | ".join(labels))
        except Exception:
            return lines
        return lines

    def _extract_notes(self, slide: Any) -> str:
        try:
            notes_slide = getattr(slide, "notes_slide", None)
            if notes_slide is None or notes_slide.notes_text_frame is None:
                return ""
            return str(notes_slide.notes_text_frame.text or "").strip()
        except Exception:
            return ""

    def _dedupe_lines(self, lines: List[str]) -> List[str]:
        deduped: List[str] = []
        seen = set()
        for line in lines:
            normalized = re.sub(r"\s+", " ", (line or "").strip().lower())
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            deduped.append(line.strip())
        return deduped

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
        deduped = self._dedupe_lines(candidates)
        return "\n".join(deduped[:200]).strip()
