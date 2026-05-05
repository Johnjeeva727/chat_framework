from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class MetadataValidationError(ValueError):
    """Raised when indexed chunk metadata fails schema validation."""


class DocumentMetadata(BaseModel):
    """Schema for chunk metadata stored alongside embeddings."""

    model_config = ConfigDict(extra="allow")

    doc_id: str
    file_name: str
    chunk_index: int
    total_chunks: int
    parent_doc_id: str
    policy_type: Optional[str] = None
    region: Optional[str] = None
    department: Optional[str] = None
    version: Optional[str] = None
    effective_date: Optional[str] = None
    source_type: str = "uploaded_document"
    page_number: Optional[int] = None
    folder: Optional[str] = None
    text: str = Field(default="")


def validate_document_metadata(metadata: dict[str, Any]) -> DocumentMetadata:
    """Validate metadata and raise a domain-specific error on failure."""

    try:
        return DocumentMetadata(**metadata)
    except ValidationError as exc:
        raise MetadataValidationError(str(exc)) from exc
