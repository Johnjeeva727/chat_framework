from __future__ import annotations

import re
from typing import Iterable


def normalize_table_rows(
    rows: Iterable[Iterable[object]],
    *,
    table_name: str | None = None,
) -> tuple[list[str], dict[str, object]]:
    normalized_rows = [[_clean_cell(cell) for cell in row] for row in rows if row]
    normalized_rows = [row for row in normalized_rows if any(row)]

    if len(normalized_rows) < 2:
        return [], {
            "table_name": table_name or "Table",
            "row_count": 0,
            "columns": [],
        }

    header_row = _normalize_headers(normalized_rows[0])
    body_rows = normalized_rows[1:]
    effective_table_name = table_name or _infer_table_name(header_row)
    formatted_rows: list[str] = [
        f"Table: {effective_table_name}",
        "Headers: " + " | ".join(header_row),
    ]
    emitted_rows = 0

    for row_index, body_row in enumerate(body_rows, start=1):
        padded = list(body_row) + [""] * max(0, len(header_row) - len(body_row))
        pairs = [
            f"{column}: {value}"
            for column, value in zip(header_row, padded)
            if column and value
        ]
        if not pairs:
            continue
        formatted_rows.append(f"Row {row_index}: " + "; ".join(pairs))
        emitted_rows += 1

    return formatted_rows, {
        "table_name": effective_table_name,
        "row_count": emitted_rows,
        "columns": header_row,
    }


def _normalize_headers(headers: list[str]) -> list[str]:
    normalized: list[str] = []
    for index, header in enumerate(headers, start=1):
        cleaned = _clean_header(header)
        normalized.append(cleaned or f"Column{index}")
    return normalized


def _infer_table_name(headers: list[str]) -> str:
    if not headers:
        return "Table"
    meaningful = [header for header in headers if header and not header.startswith("Column")]
    if not meaningful:
        return "Table"
    return " / ".join(meaningful[:3])


def _clean_header(value: object) -> str:
    text = _clean_cell(value)
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip(" :;-")


def _clean_cell(value: object) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value).strip())
