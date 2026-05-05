from __future__ import annotations

import io
import logging
import re
from typing import Any, Dict, List

import pdfplumber
from pypdf import PdfReader

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.ingestion.utils.table_normalizer import normalize_table_rows
from app.infrastructure.parsers.base import BaseParser

logger = logging.getLogger(__name__)


class PDFParser(BaseParser):
    """
    Step 6:
    - page-aware PDF parsing
    - preserve page number
    - detect simple heading-like lines
    """

    _TABLE_SETTINGS = {
        "vertical_strategy": "lines",
        "horizontal_strategy": "lines",
        "snap_tolerance": 3,
        "join_tolerance": 3,
        "intersection_tolerance": 3,
    }

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        reader = PdfReader(io.BytesIO(content))
        plumber_pdf = pdfplumber.open(io.BytesIO(content))

        blocks: List[ParsedBlock] = []
        full_text_parts: List[str] = []
        current_section_title: str | None = None
        source_document = str(
            metadata.get("file_name")
            or metadata.get("source")
            or metadata.get("blob_path")
            or "unknown.pdf"
        )

        try:
            for page_index, page in enumerate(reader.pages, start=1):
                plumber_page = plumber_pdf.pages[page_index - 1]
                lines = self._extract_page_lines(page, plumber_page)
                section_title = self._detect_page_heading(lines) or current_section_title
                current_section_title = section_title

                if lines:
                    block = ParsedBlock(
                        text="\n".join(lines),
                        block_type="pdf_page",
                        page_number=page_index,
                        section_title=section_title,
                        extra_metadata={"content_block_type": "pdf_page"},
                    )
                    blocks.append(block)
                    full_text_parts.append(block.text)

                for table_index, table in enumerate(self._extract_tables(plumber_page), start=1):
                    formatted_rows, table_metadata = normalize_table_rows(
                        table,
                        table_name=f"Page {page_index} Table {table_index}",
                    )
                    if not formatted_rows or int(table_metadata.get("row_count") or 0) <= 0:
                        continue

                    table_text = "\n".join(formatted_rows)
                    table_block = ParsedBlock(
                        text=table_text,
                        block_type="table",
                        page_number=page_index,
                        section_title=section_title,
                        extra_metadata={
                            "content_block_type": "table",
                            "table_name": table_metadata["table_name"],
                            "source_document": source_document,
                            "page_number": page_index,
                            "row_count": table_metadata["row_count"],
                            "columns": table_metadata["columns"],
                            "table_context_preserved": True,
                        },
                    )
                    blocks.append(table_block)
                    full_text_parts.append(table_text)
        except Exception:
            logger.exception("[PDFParser] Failed parsing PDF")
        finally:
            plumber_pdf.close()

        return ParsedDocument(
            text="\n\n".join(full_text_parts).strip(),
            blocks=blocks,
            parser_name="PDFParser",
            parse_strategy="page_aware_with_tables",
        )

    def _extract_page_lines(self, page: Any, plumber_page: Any) -> List[str]:
        text_candidates = [
            (page.extract_text() or "").strip(),
            (plumber_page.extract_text(layout=True, x_tolerance=2, y_tolerance=3) or "").strip(),
        ]
        best_text = max(text_candidates, key=lambda value: len(value or ""))
        if best_text:
            return [line.strip() for line in best_text.splitlines() if line.strip()]

        try:
            words = plumber_page.extract_words(
                x_tolerance=2,
                y_tolerance=3,
                use_text_flow=True,
                keep_blank_chars=False,
            )
        except Exception:
            words = []

        if not words:
            return []

        grouped_lines: List[List[str]] = []
        current_line: List[str] = []
        previous_top: float | None = None
        for word in sorted(words, key=lambda item: (round(float(item.get("top", 0))), float(item.get("x0", 0)))):
            top = float(word.get("top", 0))
            text = str(word.get("text") or "").strip()
            if not text:
                continue
            if previous_top is None or abs(top - previous_top) <= 4:
                current_line.append(text)
            else:
                if current_line:
                    grouped_lines.append(current_line)
                current_line = [text]
            previous_top = top
        if current_line:
            grouped_lines.append(current_line)
        return [" ".join(parts).strip() for parts in grouped_lines if parts]

    def _extract_tables(self, plumber_page: Any) -> List[Any]:
        tables = plumber_page.extract_tables(table_settings=self._TABLE_SETTINGS) or []
        if tables:
            return tables
        fallback_settings = dict(self._TABLE_SETTINGS)
        fallback_settings.update(
            {
                "vertical_strategy": "text",
                "horizontal_strategy": "text",
                "min_words_vertical": 1,
                "min_words_horizontal": 1,
            }
        )
        return plumber_page.extract_tables(table_settings=fallback_settings) or []

    def _detect_page_heading(self, lines: List[str]) -> str | None:
        for line in lines[:5]:
            clean = re.sub(r"\s+", " ", line).strip()
            if 3 <= len(clean) <= 120 and self._looks_like_heading(clean):
                return clean
        return None

    def _looks_like_heading(self, text: str) -> bool:
        if text.isupper():
            return True
        if re.match(r"^\d+(\.\d+)*\s+[A-Za-z]", text):
            return True
        words = text.split()
        if len(words) <= 10 and sum(w[:1].isupper() for w in words if w) >= max(1, len(words) - 1):
            return True
        return False
