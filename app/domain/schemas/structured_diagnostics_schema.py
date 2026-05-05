from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


StructuredDiagnosticCode = Literal[
    "no_table_rows_found",
    "ambiguous_metric_column",
    "ambiguous_dimension_column",
    "insufficient_rows",
    "schema_mismatch",
    "numeric_parsing_failure",
]


class StructuredDiagnostic(BaseModel):
    code: StructuredDiagnosticCode
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
