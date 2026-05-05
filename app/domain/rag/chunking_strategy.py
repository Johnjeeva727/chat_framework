from __future__ import annotations

import logging
import re
from typing import Any, Dict, List

from app.core.settings import get_settings
from app.domain.rag.document_models import ParsedBlock, ParsedDocument

logger = logging.getLogger(__name__)


class ChunkingStrategy:
    """
    Step 6 chunking strategy for structured parsed documents.

    Goals:
    - chunk structured blocks
    - preserve source-aware metadata
    - avoid mixing unrelated sections/pages/sheets
    - keep chunk sizes embedding-safe
    """

    def __init__(
        self,
        max_chars: int | None = None,
        overlap_chars: int | None = None,
        min_chunk_chars: int | None = None,
    ) -> None:
        settings = get_settings()
        max_chars = int(max_chars if max_chars is not None else settings.chunking_max_chars)
        overlap_chars = int(
            overlap_chars if overlap_chars is not None else settings.chunking_overlap_chars
        )
        min_chunk_chars = int(
            min_chunk_chars
            if min_chunk_chars is not None
            else settings.chunking_min_chunk_chars
        )
        if overlap_chars >= max_chars:
            raise ValueError("overlap_chars must be smaller than max_chars")

        self.max_chars = max_chars
        self.overlap_chars = overlap_chars
        self.min_chunk_chars = min_chunk_chars

    # =========================================================
    # PUBLIC API
    # =========================================================

    def chunk_document(self, parsed_document: ParsedDocument) -> List[Dict[str, Any]]:
        chunk_records: List[Dict[str, Any]] = []

        if not parsed_document or not parsed_document.blocks:
            logger.warning("[Chunking] Empty parsed document received")
            return []

        for block in parsed_document.blocks:
            block_chunks = self._chunk_block(block, parsed_document)
            chunk_records.extend(block_chunks)

        logger.info("[Chunking] Generated %s chunks", len(chunk_records))
        return chunk_records

    # =========================================================
    # INTERNAL HELPERS
    # =========================================================

    def _chunk_block(
        self,
        block: ParsedBlock,
        parsed_document: ParsedDocument,
    ) -> List[Dict[str, Any]]:
        text = (block.text or "").strip()
        if not text:
            return []

        if self._is_table_block(block):
            return self.chunk_table_block(block, parsed_document)

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        is_slide_like = block.block_type in {"ppt_slide", "ppt_notes"}

        if len(text) <= self.max_chars and len(lines) <= 8:
            return [self._build_chunk_record(text, block, parsed_document, "single_block")]

        if is_slide_like and len(text) <= int(self.max_chars * 1.35):
            return [self._build_chunk_record(text, block, parsed_document, "slide_block")]

        if len(lines) <= 1:
            return [
                self._build_chunk_record(chunk_text, block, parsed_document, "split_block")
                for chunk_text in self._split_text_with_overlap(text)
            ]

        semantic_chunks = self._build_semantic_chunks(lines)
        return [
            self._build_chunk_record(chunk_text, block, parsed_document, "semantic_block")
            for chunk_text in semantic_chunks
        ]

    def chunk_table_block(
        self,
        block: ParsedBlock,
        parsed_document: ParsedDocument,
    ) -> List[Dict[str, Any]]:
        """
        Chunk a table block while guaranteeing:
        1. Every data row is emitted in exactly one chunk (no row is dropped).
        2. Every chunk carries the full table header context so retrieval is
           always semantically complete (critical for 'list all X' queries).
        3. The 'complete table fits' threshold is generous (8× max_chars) so
           that small-to-medium Excel sheets (e.g. 30-row holiday lists) are
           stored as a single chunk and returned intact at retrieval time.
        """
        text = (block.text or "").strip()
        if not text:
            return []

        # ── Parse structure ───────────────────────────────────────────
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        header_lines: List[str] = []
        row_lines: List[str] = []
        for line in lines:
            if line.lower().startswith("row "):
                row_lines.append(line)
            else:
                header_lines.append(line)

        # ── Small-to-medium table: keep as one chunk ──────────────────
        # Use a generous threshold (8× max_chars) so that typical Excel
        # sheets with 30-100 rows are never split and always retrieved whole.
        max_complete_chars = int(self.max_chars * 8)
        if len(text) <= max_complete_chars:
            logger.debug(
                "[Chunking] Table fits in single chunk: %d chars, %d rows, section=%s",
                len(text),
                len(row_lines),
                block.section_title,
            )
            return [
                self._build_chunk_record(
                    text=text,
                    block=block,
                    parsed_document=parsed_document,
                    chunk_strategy="table_block_complete",
                    table_context_preserved=True,
                )
            ]

        # ── No row markers: fall back to overlap split ────────────────
        if not row_lines:
            return [
                self._build_chunk_record(
                    chunk_text,
                    block,
                    parsed_document,
                    "table_row_split_block",
                    table_context_preserved=True,
                )
                for chunk_text in self._split_text_with_overlap(text)
            ]

        # ── Large table: row-aware split, header repeated in each chunk ──
        # Each chunk: [header_lines] + [batch_of_row_lines]
        # The header is intentionally repeated so each chunk is self-contained.
        logger.info(
            "[Chunking] Large table split: %d rows, section=%s",
            len(row_lines),
            block.section_title,
        )

        chunk_records: List[Dict[str, Any]] = []
        current_rows: List[str] = []
        header_text = "\n".join(header_lines)

        for row_line in row_lines:
            candidate_rows = current_rows + [row_line]
            candidate_text = header_text + "\n" + "\n".join(candidate_rows)
            # Only flush when the CURRENT batch would exceed max_chars AND
            # there is already at least one row accumulated (avoid infinite loop
            # on a single oversized row).
            if current_rows and len(candidate_text) > self.max_chars:
                chunk_records.append(
                    self._build_table_chunk_record(
                        chunk_text=(header_text + "\n" + "\n".join(current_rows)).strip(),
                        row_lines=current_rows,
                        block=block,
                        parsed_document=parsed_document,
                    )
                )
                current_rows = [row_line]
            else:
                current_rows = candidate_rows

        # Flush the last batch (must always happen — guarantees every row emitted)
        if current_rows:
            chunk_records.append(
                self._build_table_chunk_record(
                    chunk_text=(header_text + "\n" + "\n".join(current_rows)).strip(),
                    row_lines=current_rows,
                    block=block,
                    parsed_document=parsed_document,
                )
            )

        logger.info(
            "[Chunking] Large table produced %d chunks for section=%s",
            len(chunk_records),
            block.section_title,
        )

        return [record for record in chunk_records if record.get("text")]

    def _build_semantic_chunks(self, lines: List[str]) -> List[str]:
        chunks: List[str] = []
        current_lines: List[str] = []
        current_len = 0
        target_chars = max(self.min_chunk_chars, self.max_chars - self.overlap_chars)

        for line in lines:
            if len(line) > self.max_chars:
                if current_lines:
                    chunks.append("\n".join(current_lines).strip())
                    current_lines = []
                    current_len = 0
                chunks.extend(self._split_text_with_overlap(line))
                continue

            projected_len = current_len + len(line) + (1 if current_lines else 0)
            should_flush = False

            if current_lines and projected_len > self.max_chars:
                should_flush = True
            elif (
                current_lines
                and current_len >= target_chars
                and self._looks_like_boundary(line)
            ):
                should_flush = True

            if should_flush:
                chunks.append("\n".join(current_lines).strip())
                current_lines = self._collect_overlap_lines(current_lines)
                current_len = len("\n".join(current_lines).strip())

            current_lines.append(line)
            current_len = len("\n".join(current_lines).strip())

        if current_lines:
            chunks.append("\n".join(current_lines).strip())

        return [chunk for chunk in chunks if chunk]

    def _collect_overlap_lines(self, lines: List[str]) -> List[str]:
        overlap: List[str] = []
        running_len = 0

        for line in reversed(lines):
            extra = len(line) + (1 if overlap else 0)
            if running_len + extra > self.overlap_chars:
                break
            overlap.insert(0, line)
            running_len += extra

        return overlap

    def _split_text_with_overlap(self, text: str) -> List[str]:
        chunks: List[str] = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = min(start + self.max_chars, text_length)
            if end < text_length:
                boundary = text.rfind(" ", start, end)
                if boundary > start + int(self.max_chars * 0.6):
                    end = boundary

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(chunk_text)

            if end >= text_length:
                break

            start = max(0, end - self.overlap_chars)

        return chunks

    def _looks_like_boundary(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return True
        if stripped.endswith(":"):
            return True
        if stripped[:1] in {"-", "*"} or re.match(r"^\d+[\.\)]\s+", stripped):
            return True
        if len(stripped) <= 120 and (
            stripped.isupper()
            or stripped.istitle()
            or stripped.lower().startswith(("section ", "chapter ", "policy ", "appendix "))
        ):
            return True
        return False

    def _build_table_chunk_record(
        self,
        *,
        chunk_text: str,
        row_lines: List[str],
        block: ParsedBlock,
        parsed_document: ParsedDocument,
    ) -> Dict[str, Any]:
        row_numbers = [self._parse_row_number(line) for line in row_lines]
        row_numbers = [value for value in row_numbers if value is not None]
        return self._build_chunk_record(
            text=chunk_text,
            block=block,
            parsed_document=parsed_document,
            chunk_strategy="table_row_split_block",
            table_context_preserved=True,
            row_start=min(row_numbers) if row_numbers else block.row_start,
            row_end=max(row_numbers) if row_numbers else block.row_end,
        )

    def _parse_row_number(self, line: str) -> int | None:
        match = re.match(r"^Row\s+(\d+)\s*:", (line or "").strip(), re.IGNORECASE)
        if not match:
            return None
        try:
            return int(match.group(1))
        except ValueError:
            return None

    def _build_chunk_record(
        self,
        text: str,
        block: ParsedBlock,
        parsed_document: ParsedDocument,
        chunk_strategy: str,
        table_context_preserved: bool = False,
        row_start: int | None = None,
        row_end: int | None = None,
    ) -> Dict[str, Any]:
        return {
            "text": text,
            "block_type": block.block_type,
            "page_number": block.page_number,
            "section_title": block.section_title,
            "sheet_name": block.sheet_name,
            "row_start": row_start if row_start is not None else block.row_start,
            "row_end": row_end if row_end is not None else block.row_end,
            "parser_name": parsed_document.parser_name,
            "parse_strategy": parsed_document.parse_strategy,
            "chunk_strategy": chunk_strategy,
            "table_context_preserved": table_context_preserved,
            "extra_metadata": block.extra_metadata or {},
        }

    def _is_table_block(self, block: ParsedBlock) -> bool:
        return block.block_type in {"xlsx_row", "csv_row", "table", "xlsx_table", "csv_table"}
