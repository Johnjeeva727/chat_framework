from __future__ import annotations
 
import csv
import io
import logging
from typing import Any, Dict, List
 
from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser
from app.infrastructure.parsers.table_utils import infer_range_label, is_row_empty, normalize_cell
 
logger = logging.getLogger(__name__)
 
 
class CSVParser(BaseParser):
    """Parse CSV/TSV into table-aware blocks."""
 
    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            content_type = (metadata.get("content_type") or "").lower().strip()
            delimiter = "\t" if content_type == "tsv" else ","
            text = content.decode("utf-8", errors="ignore")
            reader = csv.reader(io.StringIO(text), delimiter=delimiter)
 
            rows: List[List[str]] = [[normalize_cell(cell) for cell in row] for row in reader]
            tables = self._split_into_tables(rows)
 
            blocks: List[ParsedBlock] = []
            full_text_parts: List[str] = []
 
            for table_index, table_rows in enumerate(tables, start=1):
                if len(table_rows) < 2:
                    continue
                headers = table_rows[0]
                header_line = " | ".join(headers)
                lines = [
                    "Sheet: CSV Data",
                    f"Headers: {header_line}",
                ]
                for row_idx, row in enumerate(table_rows[1:], start=1):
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
                        lines.append(f"Row {row_idx}: " + "; ".join(pairs))
 
                block_text = "\n".join(lines).strip()
                if not block_text:
                    continue
                blocks.append(
                    ParsedBlock(
                        text=block_text,
                        block_type="table",
                        section_title=f"CSV Table {table_index}",
                        row_start=1,
                        row_end=max(1, len(table_rows) - 1),
                    )
                )
                full_text_parts.append(block_text)
 
            return ParsedDocument(
                text="\n\n".join(full_text_parts).strip(),
                blocks=blocks,
                parser_name="CSVParser",
                parse_strategy="table_grouped",
            )
        except Exception as exc:
            logger.exception("[CSVParser] Failed parsing CSV/TSV")
            return ParsedDocument(
                text=f"Parser error in CSVParser: {exc}",
                blocks=[],
                parser_name="CSVParser",
                parse_strategy="error",
            )
 
    def _split_into_tables(self, rows: List[List[str]]) -> List[List[List[str]]]:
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
