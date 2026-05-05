from __future__ import annotations

import logging
import re
from typing import List

from app.core.settings import get_settings
from app.domain.rag.models import RetrievedDocument

logger = logging.getLogger(__name__)


class ContextCompressor:
    """
    Compresses retrieved context before prompt building.
    Keeps the top-ranked chunks and respects a configurable per-doc character limit.

    The limit is intentionally generous for table/spreadsheet chunks so that
    structured data (e.g. a 30-row holiday list) is never silently truncated
    before it reaches the LLM.  The limit is read from settings so it can be
    tuned per-environment via config without a code change.
    """

    def __init__(
        self,
        max_docs: int | None = None,
        max_chars_per_doc: int | None = None,
    ) -> None:
        settings = get_settings()
        self._max_docs = (
            max_docs
            if max_docs is not None
            else int(getattr(settings, "rag_max_context_docs", 6))
        )
        self._max_chars_per_doc = (
            max_chars_per_doc
            if max_chars_per_doc is not None
            else int(getattr(settings, "rag_max_chars_per_doc", 6000))
        )

    def compress(
        self,
        docs: List[RetrievedDocument],
    ) -> List[RetrievedDocument]:
        selected = docs[: self._max_docs]
        compressed: List[RetrievedDocument] = []

        for doc in selected:
            trimmed_text = self._truncate_at_sentence(
                (doc.text or "").strip(),
                self._max_chars_per_doc,
            )
            if len(trimmed_text) < len((doc.text or "").strip()):
                logger.debug(
                    "[ContextCompressor] Doc truncated: original=%d chars, trimmed=%d chars, "
                    "doc_id=%s, section=%s",
                    len(doc.text or ""),
                    len(trimmed_text),
                    doc.id,
                    (doc.metadata or {}).get("section_title", ""),
                )

            compressed.append(
                RetrievedDocument(
                    id=doc.id,
                    score=doc.score,
                    text=trimmed_text,
                    metadata=dict(doc.metadata or {}),
                )
            )

        logger.info(
            "[ContextCompressor] input_docs=%s output_docs=%s max_chars_per_doc=%s",
            len(docs),
            len(compressed),
            self._max_chars_per_doc,
        )
        return compressed

    def _truncate_at_sentence(self, text: str, max_chars: int) -> str:
        source = (text or "").strip()
        if len(source) <= max_chars:
            return source

        # For table/spreadsheet blocks, truncate at a row boundary (lines starting with "Row ")
        # rather than a sentence boundary to avoid cutting mid-row.
        if "Row 1:" in source or source.startswith("Sheet:"):
            return self._truncate_table_at_row_boundary(source, max_chars)

        # General text: truncate at sentence boundary.
        parts = re.split(r"([.!?](?:\s+|\n))", source)
        sentences: List[str] = []
        i = 0
        while i < len(parts):
            body = parts[i] if i < len(parts) else ""
            sep = parts[i + 1] if i + 1 < len(parts) else ""
            sentence = f"{body}{sep}".strip()
            if sentence:
                sentences.append(sentence)
            i += 2

        if not sentences:
            return self._truncate_at_word_boundary(source, max_chars)

        output: List[str] = []
        current_len = 0
        for sentence in sentences:
            candidate_len = len(sentence) if not output else current_len + 1 + len(sentence)
            if candidate_len > max_chars:
                break
            output.append(sentence)
            current_len = candidate_len

        if output:
            return " ".join(output).strip()

        return self._truncate_at_word_boundary(sentences[0], max_chars)

    def _truncate_table_at_row_boundary(self, text: str, max_chars: int) -> str:
        """
        For table chunks, preserve whole rows.  Never cut mid-row.
        Header lines (Sheet:, Headers:, Total rows:) are always included.
        """
        lines = text.splitlines()
        header_lines: List[str] = []
        row_lines: List[str] = []
        for line in lines:
            stripped = line.strip()
            if stripped.lower().startswith("row "):
                row_lines.append(line)
            else:
                header_lines.append(line)

        header_text = "\n".join(header_lines)
        if len(header_text) >= max_chars:
            # Even the header exceeds limit — return as-is (config needs tuning)
            return header_text[:max_chars]

        output_rows: List[str] = []
        current_len = len(header_text)
        for row in row_lines:
            candidate_len = current_len + 1 + len(row)
            if candidate_len > max_chars:
                break
            output_rows.append(row)
            current_len = candidate_len

        result_lines = header_lines + output_rows
        if len(output_rows) < len(row_lines):
            omitted = len(row_lines) - len(output_rows)
            logger.warning(
                "[ContextCompressor] Table truncated at row boundary: "
                "%d rows kept, %d rows omitted. Raise rag_max_chars_per_doc in config.",
                len(output_rows),
                omitted,
            )
        return "\n".join(result_lines).strip()

    def _truncate_at_word_boundary(self, text: str, max_chars: int) -> str:
        words = (text or "").split()
        if not words:
            return ""

        output: List[str] = []
        current_len = 0
        for word in words:
            candidate_len = len(word) if not output else current_len + 1 + len(word)
            if candidate_len > max_chars:
                break
            output.append(word)
            current_len = candidate_len

        if output:
            return " ".join(output).strip()

        return words[0].strip()
