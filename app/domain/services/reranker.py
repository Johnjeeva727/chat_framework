from __future__ import annotations

import json
import logging
import re
from typing import List

from app.core.settings import get_settings
from app.infrastructure.llm.base import BaseLLM
from app.infrastructure.vector_store.base import VectorStoreResult

logger = logging.getLogger(__name__)


class Reranker:
    """Apply cross-encoder or LLM-based reranking to candidate chunks."""

    def __init__(self, llm: BaseLLM | None = None) -> None:
        self._llm = llm
        self._settings = get_settings()
        self._cross_encoder = None

        if self._settings.reranker_type == "cross_encoder":
            try:
                from sentence_transformers import CrossEncoder

                self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception:
                self._cross_encoder = None

    async def rerank(
        self,
        query: str,
        candidates: List[VectorStoreResult],
        top_n: int = 5,
    ) -> List[VectorStoreResult]:
        if not candidates:
            return []

        original_top_1 = candidates[0].id
        reranked = await self._cross_encode(query, candidates)
        if reranked is None:
            reranked = await self._llm_rerank(query, candidates)
        if reranked is None:
            logger.info("reranking_skipped")
            return candidates[:top_n]

        logger.info(
            "reranking_applied",
            extra={
                "original_top_1_chunk_id": original_top_1,
                "reranked_top_1_chunk_id": reranked[0].id,
                "score_delta": reranked[0].score - candidates[0].score,
            },
        )
        return reranked[:top_n]

    async def _cross_encode(
        self,
        query: str,
        candidates: List[VectorStoreResult],
    ) -> List[VectorStoreResult] | None:
        if self._cross_encoder is None:
            return None
        try:
            scores = self._cross_encoder.predict([(query, item.text or item.metadata.get("text", "")) for item in candidates])
            reranked = [
                VectorStoreResult(id=item.id, score=float(score), metadata=item.metadata, text=item.text)
                for item, score in zip(candidates, scores)
            ]
            return sorted(reranked, key=lambda item: item.score, reverse=True)
        except Exception:
            logger.warning("cross_encoder_rerank_failed", exc_info=True)
            return None

    async def _llm_rerank(
        self,
        query: str,
        candidates: List[VectorStoreResult],
    ) -> List[VectorStoreResult] | None:
        if self._llm is None:
            return None
        passages = [{"index": idx, "text": item.text or item.metadata.get("text", "")} for idx, item in enumerate(candidates)]
        try:
            response = await self._llm.generate(
                prompt=json.dumps({"query": query, "passages": passages}),
                system_prompt="You are a relevance judge. Given a query and passages, rank the passages from most to least relevant. Return only a JSON array of indices in ranked order.",
            )
            ordering = self._parse_ordering(response, len(candidates))
            ranked = [candidates[idx] for idx in ordering if isinstance(idx, int) and 0 <= idx < len(candidates)]
            return ranked or None
        except Exception:
            logger.warning("llm_rerank_failed", exc_info=True)
            return None

    def _parse_ordering(self, response: str, candidate_count: int) -> List[int]:
        cleaned = str(response or "").strip()
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\[[\s\d,]+\]", cleaned)
            if not match:
                raise
            parsed = json.loads(match.group(0))

        if not isinstance(parsed, list):
            raise ValueError("Reranker response must be a JSON list")

        seen: set[int] = set()
        ordering: List[int] = []
        for item in parsed:
            if not isinstance(item, int):
                continue
            if 0 <= item < candidate_count and item not in seen:
                seen.add(item)
                ordering.append(item)

        for idx in range(candidate_count):
            if idx not in seen:
                ordering.append(idx)
        return ordering
