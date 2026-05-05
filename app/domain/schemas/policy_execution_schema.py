from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.domain.schemas.citation_schema import Citation


PolicyQueryMode = Literal["semantic_retrieval", "structured_analytics", "hybrid"]
StructuredOperation = Literal[
    "lookup",
    "sum",
    "average",
    "count",
    "min",
    "max",
    "compare",
    "group_summary",
]


class StructuredTableReference(BaseModel):
    source_id: Optional[str] = None
    document_name: Optional[str] = None
    section: Optional[str] = None
    sheet_name: Optional[str] = None
    page_number: Optional[int] = None
    snippet: Optional[str] = None
    row_count: int = 0


class PolicyQueryPlan(BaseModel):
    mode: PolicyQueryMode = "semantic_retrieval"
    operation: Optional[StructuredOperation] = None
    requires_exact_result: bool = False
    asks_for_citation: bool = False
    asks_for_explanation: bool = False
    reasoning: List[str] = Field(default_factory=list)
    retrieval_filters: Dict[str, Any] = Field(default_factory=dict)
    expanded_query: Optional[str] = None
    anchors: List[str] = Field(default_factory=list)


class StructuredAnalyticsResult(BaseModel):
    success: bool = False
    answer: str = ""
    exact: bool = False
    operation: Optional[StructuredOperation] = None
    value: Optional[Any] = None
    metric_column: Optional[str] = None
    dimension_column: Optional[str] = None
    rows_considered: int = 0
    matched_rows: int = 0
    groups: List[Dict[str, Any]] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    references: List[StructuredTableReference] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
