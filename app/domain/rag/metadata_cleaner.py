from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel

from app.core.settings import get_settings


class StructuredReference(BaseModel):
    page: Optional[str] = None
    section: Optional[str] = None
    sheet: Optional[str] = None
    row: Optional[str] = None
    table: Optional[str] = None


class RetrievalMetadataCleaner:
    def __init__(self) -> None:
        self._settings = get_settings()

    def clean(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        allowed_fields = {
            field.strip()
            for field in self._settings.citation_metadata_allowed_fields.split(",")
            if field.strip()
        }
        cleaned = {
            key: value
            for key, value in (metadata or {}).items()
            if key in allowed_fields and value not in (None, "", [], {})
        }

        reference = self.build_reference(metadata)
        if reference is not None:
            cleaned["structured_reference"] = reference.model_dump(exclude_none=True)
        return cleaned

    def build_reference(self, metadata: Dict[str, Any]) -> Optional[StructuredReference]:
        row_start = metadata.get("row_start")
        row_end = metadata.get("row_end")
        row_value = None
        if row_start is not None:
            row_value = (
                str(row_start)
                if row_end in (None, "", row_start)
                else f"{row_start}-{row_end}"
            )

        reference = StructuredReference(
            page=self._optional_string(metadata.get("page_number")),
            section=self._optional_string(metadata.get("section_title")),
            sheet=self._optional_string(metadata.get("sheet_name")),
            row=row_value,
            table=self._optional_string(metadata.get("table_name")),
        )
        if any(value for value in reference.model_dump().values()):
            return reference
        return None

    def location_text(self, metadata: Dict[str, Any]) -> str:
        reference = self.build_reference(metadata or {})
        if reference is None:
            return ""
        return ", ".join(
            f"{key.capitalize()}: {value}"
            for key, value in reference.model_dump(exclude_none=True).items()
        )

    def snippet(self, text: str) -> str:
        limit = self._settings.citation_snippet_length
        return (text or "")[:limit]

    def _optional_string(self, value: Any) -> Optional[str]:
        if value in (None, "", [], {}):
            return None
        return str(value)
