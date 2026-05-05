from __future__ import annotations

import logging
from typing import Dict, List

from app.domain.rag.models import RetrievedDocument

logger = logging.getLogger(__name__)


class CitationBuilder:
    """
    Step 8:
    Builds user-facing citations from retrieved chunk metadata.
    """

    def build(self, docs: List[RetrievedDocument]) -> List[Dict[str, str]]:
        citations: List[Dict[str, str]] = []
        seen = set()

        for doc in docs:
            meta = doc.metadata or {}

            source = str(meta.get("source") or meta.get("file_name") or "unknown_source")
            page = meta.get("page_number")
            section = meta.get("section_title")
            sheet = meta.get("sheet_name")

            key = (source, page, section, sheet)
            if key in seen:
                continue
            seen.add(key)

            citation = {
                "source": source,
                "page": str(page) if page is not None else "",
                "section": str(section) if section is not None else "",
                "sheet": str(sheet) if sheet is not None else "",
            }
            citations.append(citation)

        logger.info("[CitationBuilder] citations_built=%s", len(citations))
        return citations