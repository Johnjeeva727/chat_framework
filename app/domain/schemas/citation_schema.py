from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel


class CitationReference(BaseModel):
    page: Optional[str] = None
    section: Optional[str] = None
    sheet: Optional[str] = None
    row: Optional[str] = None
    table: Optional[str] = None


class Citation(BaseModel):
    source_type: Literal["uploaded_document", "mock_api", "llm_generated"]
    source_id: Optional[str] = None
    document_name: Optional[str] = None
    section: Optional[str] = None
    page_number: Optional[int] = None
    row_start: Optional[int] = None
    row_end: Optional[int] = None
    sheet_name: Optional[str] = None
    table_name: Optional[str] = None
    chunk_text: Optional[str] = None
    folder: Optional[str] = None
    api_name: Optional[str] = None
    api_endpoint: Optional[str] = None
    model_name: Optional[str] = None
    confidence: Optional[float] = None
    retrieved_at: Optional[str] = None
    page: Optional[str] = None
    snippet: Optional[str] = None
    url: Optional[str] = None
    reference: Optional[CitationReference] = None
