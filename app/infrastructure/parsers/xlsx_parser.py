from __future__ import annotations

import io
import logging
from datetime import datetime
from typing import Any, Dict, List, Tuple

import pandas as pd

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser
from app.infrastructure.parsers.table_utils import (
    forward_fill,
    infer_range_label,
    is_row_empty,
    normalize_cell,
)

logger = logging.getLogger(__name__)


class XLSXParser(BaseParser):
    """
    Structured spreadsheet parser with complete row preservation.

    Key design decisions:
    - ALL data rows are emitted — no truncation at parse time.
    - Large tables are chunked in ChunkingStrategy, not here.
    - Each chunk carries full header context so retrieval is lossless.
    - Sheets with merged/multi-level headers are handled by _merge_headers.
    - Dates are normalised to DD-Mon-YYYY for human-readable embedding text.
    """

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            extension = self._resolve_extension(metadata)
            if extension == "xls":
                engine = "xlrd"
            elif extension == "ods":
                engine = "odf"
            else:
                engine = "openpyxl"

            workbook = pd.read_excel(
                io.BytesIO(content),
                sheet_name=None,
                header=None,
                engine=engine,
                dtype=object,
            )

            blocks: List[ParsedBlock] = []
            full_text_parts: List[str] = []

            for sheet_name, frame in workbook.items():
                if frame.empty:
                    logger.debug("[XLSXParser] Skipping empty sheet: %s", sheet_name)
                    continue

                rows = [
                    [normalize_cell(cell) for cell in row]
                    for row in frame.fillna("").values.tolist()
                ]
                tables = self._split_into_tables(rows)
                sheet_row_offset = 0

                for table_index, table_rows in enumerate(tables, start=1):
                    table_text, row_count = self._table_to_text(table_rows, str(sheet_name))
                    if not table_text:
                        sheet_row_offset += len(table_rows)
                        continue

                    row_start = sheet_row_offset + 1
                    row_end = sheet_row_offset + row_count
                    sheet_row_offset += len(table_rows)

                    blocks.append(
                        ParsedBlock(
                            text=table_text,
                            block_type="table",
                            sheet_name=str(sheet_name),
                            row_start=row_start,
                            row_end=row_end,
                            section_title=f"{sheet_name} Table {table_index}",
                        )
                    )
                    full_text_parts.append(table_text)

                logger.info(
                    "[XLSXParser] Sheet '%s': %d table(s) parsed, %d block(s) created",
                    sheet_name,
                    len(tables),
                    len([b for b in blocks if b.sheet_name == str(sheet_name)]),
                )

            total_rows = sum(
                b.text.count("\nRow ")
                for b in blocks
            )
            logger.info(
                "[XLSXParser] Parsed %d block(s) with ~%d data rows across all sheets",
                len(blocks),
                total_rows,
            )

            return ParsedDocument(
                text="\n\n".join(full_text_parts).strip(),
                blocks=blocks,
                parser_name="XLSXParser",
                parse_strategy="table_grouped_complete",
            )

        except Exception as exc:
            logger.exception("[XLSXParser] Failed parsing spreadsheet")
            return ParsedDocument(
                text=f"Parser error in XLSXParser: {exc}",
                blocks=[],
                parser_name="XLSXParser",
                parse_strategy="error",
            )

    # ------------------------------------------------------------------
    # Table splitting
    # ------------------------------------------------------------------

    def _split_into_tables(self, rows: List[List[str]]) -> List[List[List[str]]]:
        """Split a sheet's rows into logical tables separated by empty rows."""
        tables: List[List[List[str]]] = []
        current: List[List[str]] = []

        for row in rows:
            if is_row_empty(row):
                if current:
                    tables.append(current)
                    current = []
                continue
            current.append(row)

        if current:
            tables.append(current)
        return tables

    # ------------------------------------------------------------------
    # Table → text conversion (complete, no row truncation)
    # ------------------------------------------------------------------

    def _table_to_text(
        self,
        table_rows: List[List[str]],
        sheet_name: str,
    ) -> Tuple[str, int]:
        """
        Convert all rows of a logical table into a text block.

        Returns:
            (text_block, data_row_count)

        Every data row is included. The chunk splitter (ChunkingStrategy)
        is responsible for splitting large tables into retrieval-safe chunks,
        each carrying the header context.
        """
        if not table_rows:
            return "", 0

        header_depth = self._infer_header_depth(table_rows)
        header_rows = table_rows[:header_depth]
        data_rows = table_rows[header_depth:]
        if not data_rows:
            return "", 0

        width = max(len(row) for row in table_rows)
        normalized_headers = self._merge_headers(header_rows, width)
        header_line = " | ".join(normalized_headers)

        lines: List[str] = [
            f"Sheet: {sheet_name}",
            f"Headers: {header_line}",
            f"Total rows: {len(data_rows)}",
        ]

        for idx, row in enumerate(data_rows, start=1):
            normalized_row = self._pad(row, width)
            pairs: List[str] = []
            for col_idx, value in enumerate(normalized_row):
                if not value:
                    continue
                header = (
                    normalized_headers[col_idx]
                    if col_idx < len(normalized_headers)
                    else f"column_{col_idx + 1}"
                )
                pairs.append(f"{header}: {value}")
                pairs.extend(self._date_signals(header=header, value=value))
                label = infer_range_label(value, header)
                if label:
                    pairs.append(f"range_label: {label}")
            if pairs:
                lines.append(f"Row {idx}: " + "; ".join(pairs))

        return "\n".join(lines).strip(), len(data_rows)

    # ------------------------------------------------------------------
    # Header inference
    # ------------------------------------------------------------------

    def _infer_header_depth(self, table_rows: List[List[str]]) -> int:
        if len(table_rows) < 2:
            return 1
        first = table_rows[0]
        second = table_rows[1]
        if not self._is_header_like(first):
            return 1
        if self._is_header_like(second) and not self._looks_like_data_row(second):
            return 2
        return 1

    def _is_header_like(self, row: List[str]) -> bool:
        non_empty = [cell for cell in row if cell]
        if not non_empty:
            return False
        numeric_cells = sum(
            1 for cell in non_empty if cell.replace(".", "", 1).isdigit()
        )
        return numeric_cells <= max(1, len(non_empty) // 2)

    def _looks_like_data_row(self, row: List[str]) -> bool:
        data_signals = 0
        for cell in row:
            value = (cell or "").strip().lower()
            if not value:
                continue
            if any(ch.isdigit() for ch in value):
                data_signals += 1
            if "-" in value or ">" in value or "<" in value:
                data_signals += 1
        return data_signals >= 2

    def _merge_headers(self, header_rows: List[List[str]], width: int) -> List[str]:
        merged: List[str] = []
        filled_rows = [forward_fill(self._pad(row, width)) for row in header_rows]
        for col_idx in range(width):
            parts: List[str] = []
            for row in filled_rows:
                value = row[col_idx].strip()
                if value and value not in parts:
                    parts.append(value)
            merged.append(" / ".join(parts) if parts else f"column_{col_idx + 1}")
        return merged

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def _pad(self, row: List[str], width: int) -> List[str]:
        return row + [""] * (width - len(row))

    def _date_signals(self, *, header: str, value: str) -> List[str]:
        """Emit human-readable weekday and weekend signals for date-valued cells."""
        try:
            parsed = datetime.strptime(str(value).strip(), "%d-%b-%Y")
        except ValueError:
            return []
        prefix = str(header or "date").strip()
        return [
            f"{prefix} weekday: {parsed.strftime('%A')}",
            f"{prefix} is_weekend: {'yes' if parsed.weekday() >= 5 else 'no'}",
        ]
