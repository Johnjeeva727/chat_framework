from __future__ import annotations

import logging
from typing import List

from app.infrastructure.llm.base import BaseLLM
from app.infrastructure.vector_store.base import VectorStoreResult
from app.observability.token_usage import token_count, truncate_if_needed

logger = logging.getLogger(__name__)


class ContextCompressor:
    """Compress retrieved chunks when they exceed the answering token budget."""

    _STRUCTURED_BLOCK_TYPES = {
        "table",
        "xlsx_row",
        "xlsx_table",
        "csv_row",
        "csv_table",
        "ppt_slide",
        "ppt_notes",
    }

    def __init__(self, llm: BaseLLM | None = None) -> None:
        self._llm = llm
        self._model_name = self._resolve_model_name(llm)

    async def compress(
        self,
        query: str,
        chunks: List[VectorStoreResult],
        max_tokens: int = 2000,
    ) -> List[VectorStoreResult]:
        original_tokens = sum(self._estimate_tokens(item.text or item.metadata.get("text", "")) for item in chunks)
        if original_tokens <= max_tokens:
            return chunks

        if self._llm is None:
            return self._trim_to_budget(chunks, max_tokens)

        compressed: List[VectorStoreResult] = []
        running_tokens = 0
        for item in chunks:
            source_text = item.text or item.metadata.get("text", "")
            if not source_text.strip():
                continue

            if self._should_preserve_full_chunk(item):
                candidate = source_text
            else:
                candidate = await self._extract_relevant_text(query=query, source_text=source_text)

            candidate = (candidate or "").strip()
            if not candidate:
                continue

            candidate_tokens = self._estimate_tokens(candidate)
            remaining_budget = max_tokens - running_tokens
            if remaining_budget <= 0:
                break
            if self._should_preserve_full_chunk(item):
                if candidate_tokens > remaining_budget and compressed:
                    break
            elif candidate_tokens > remaining_budget:
                candidate = self._truncate_text(candidate, remaining_budget, preserve_rows=self._looks_row_or_table_text(candidate))
                candidate_tokens = self._estimate_tokens(candidate)
            if not candidate.strip():
                continue

            metadata = dict(item.metadata)
            metadata["text"] = candidate
            compressed.append(
                VectorStoreResult(
                    id=item.id,
                    score=item.score,
                    metadata=metadata,
                    text=candidate,
                )
            )
            running_tokens += candidate_tokens

        if not compressed:
            return self._trim_to_budget(chunks, max_tokens)

        compressed_tokens = sum(self._estimate_tokens(item.text or item.metadata.get("text", "")) for item in compressed)
        logger.info(
            "context_compression_applied",
            extra={
                "original_token_estimate": original_tokens,
                "compressed_token_estimate": compressed_tokens,
                "chunks_before": len(chunks),
                "chunks_after": len(compressed),
            },
        )
        return compressed

    async def _extract_relevant_text(self, *, query: str, source_text: str) -> str:
        try:
            return await self._llm.generate(
                prompt=source_text,
                system_prompt=(
                    "You are compressing retrieved enterprise document context for grounded QA.\n"
                    f"Keep only the lines, bullets, rows, values, and short passages directly relevant to answering: '{query}'.\n"
                    "Preserve exact numbers, dates, table rows, and policy names.\n"
                    "Return extracted source text only. Do not paraphrase. If nothing is relevant, return an empty string."
                ),
            )
        except Exception:
            return source_text

    def _trim_to_budget(self, chunks: List[VectorStoreResult], max_tokens: int) -> List[VectorStoreResult]:
        trimmed: List[VectorStoreResult] = []
        running_tokens = 0
        for item in chunks:
            source_text = item.text or item.metadata.get("text", "")
            if not source_text.strip():
                continue
            remaining_budget = max_tokens - running_tokens
            if remaining_budget <= 0:
                break
            candidate = source_text
            candidate_tokens = self._estimate_tokens(candidate)
            if candidate_tokens > remaining_budget:
                candidate = self._truncate_text(candidate, remaining_budget, preserve_rows=self._looks_row_or_table_text(candidate))
                candidate_tokens = self._estimate_tokens(candidate)
            if not candidate.strip():
                continue
            metadata = dict(item.metadata)
            metadata["text"] = candidate
            trimmed.append(
                VectorStoreResult(
                    id=item.id,
                    score=item.score,
                    metadata=metadata,
                    text=candidate,
                )
            )
            running_tokens += candidate_tokens
        return trimmed or chunks[:1]

    def _truncate_text(self, text: str, token_budget: int, *, preserve_rows: bool) -> str:
        if token_budget <= 0:
            return ""
        if self._estimate_tokens(text) <= token_budget:
            return text
        if preserve_rows:
            kept_lines: List[str] = []
            running_tokens = 0
            for line in text.splitlines():
                clean = line.strip()
                if not clean:
                    continue
                line_tokens = self._estimate_tokens(clean)
                separator_tokens = 1 if kept_lines else 0
                projected = running_tokens + separator_tokens + line_tokens
                if projected > token_budget:
                    break
                kept_lines.append(clean)
                running_tokens = projected
            if kept_lines:
                return "\n".join(kept_lines).strip()
        return truncate_if_needed(
            text,
            max_tokens=token_budget,
            model_name=self._model_name,
        ).strip()

    def _looks_row_or_table_text(self, text: str) -> bool:
        lowered = (text or "").lower()
        return "headers:" in lowered or "table:" in lowered or "row " in lowered

    def _should_preserve_full_chunk(self, item: VectorStoreResult) -> bool:
        metadata = item.metadata or {}
        block_type = str(metadata.get("content_block_type") or metadata.get("block_type") or "").strip().lower()
        if block_type in self._STRUCTURED_BLOCK_TYPES:
            return True
        return bool(metadata.get("table_context_preserved"))

    def _estimate_tokens(self, text: str) -> int:
        return token_count(text or "", model_name=self._model_name)

    def _resolve_model_name(self, llm: BaseLLM | None) -> str | None:
        if llm is None:
            return None
        resolver = getattr(llm, "_resolved_model_name", None)
        if callable(resolver):
            try:
                return str(resolver())
            except Exception:
                return None
        for attr in ("model_name", "deployment", "deployment_name", "model"):
            value = getattr(llm, attr, None)
            if value:
                return str(value)
        return None
