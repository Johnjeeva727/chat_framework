from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Dict, List, Optional

from app.core.settings import get_settings
from app.domain.rag.query_filter_builder import QueryFilterBuilder
from app.infrastructure.vector_store.base import BaseVectorStore, VectorStoreResult

logger = logging.getLogger(__name__)

try:
    from rank_bm25 import BM25Okapi
except Exception:  # pragma: no cover
    BM25Okapi = None


class HybridRetriever:
    """Fuse semantic and BM25 retrieval with reciprocal-rank fusion."""

    def __init__(self, vector_store: BaseVectorStore, bm25_index=None):
        self._vector_store = vector_store
        self._bm25_index = bm25_index
        self._bm25_corpus_ids: tuple[str, ...] = ()
        self._settings = get_settings()

    async def retrieve(
        self,
        query: str,
        query_embedding: List[float],
        filters: Optional[Dict[str, str]] = None,
        k: int = 5,
        semantic_weight: float | None = None,
        keyword_weight: float | None = None,
    ) -> List[VectorStoreResult]:
        semantic_weight = float(
            semantic_weight
            if semantic_weight is not None
            else self._settings.hybrid_retrieval_dense_weight
        )
        keyword_weight = float(
            keyword_weight
            if keyword_weight is not None
            else self._settings.hybrid_retrieval_keyword_weight
        )
        prefer_table_chunks = bool(self._settings.table_retrieval_boost) and QueryFilterBuilder.detects_tabular_query(query)
        semantic_results = await self._vector_store.similarity_search(
            query_embedding=query_embedding,
            k=max(k * 4, 24),
            filters=filters,
        )

        if self._bm25_index is None and BM25Okapi is None:
            keyword_results = await self._naive_keyword_search(
                query=query,
                filters=filters,
                k=max(k * 4, 24),
                prefer_table_chunks=prefer_table_chunks,
            )
            if not keyword_results:
                logger.info(
                    "retrieval_arm_counts",
                    extra={
                        "retriever_dense_count": len(semantic_results),
                        "retriever_keyword_count": 0,
                        "retriever_fused_count": min(len(semantic_results), k),
                    },
                )
                return semantic_results[:k]
            fused = self._fuse_rankings(
                semantic_results,
                keyword_results,
                k,
                semantic_weight,
                keyword_weight,
                prefer_table_chunks=prefer_table_chunks,
            )
            logger.info(
                "retrieval_arm_counts",
                extra={
                    "retriever_dense_count": len(semantic_results),
                    "retriever_keyword_count": len(keyword_results),
                    "retriever_fused_count": len(fused),
                },
            )
            return fused

        try:
            keyword_results = await self._keyword_search(query=query, filters=filters, k=max(k * 4, 24))
        except Exception as exc:
            logger.warning(
                "retrieval_keyword_failed",
                extra={"error": str(exc), "query": query},
                exc_info=True,
            )
            logger.info(
                "retrieval_arm_counts",
                extra={
                    "retriever_dense_count": len(semantic_results),
                    "retriever_keyword_count": 0,
                    "retriever_fused_count": min(len(semantic_results), k),
                },
            )
            return semantic_results[:k]

        if not keyword_results:
            logger.info(
                "retrieval_arm_counts",
                extra={
                    "retriever_dense_count": len(semantic_results),
                    "retriever_keyword_count": 0,
                    "retriever_fused_count": min(len(semantic_results), k),
                },
            )
            return semantic_results[:k]

        fused = self._fuse_rankings(
            semantic_results,
            keyword_results,
            k,
            semantic_weight,
            keyword_weight,
            prefer_table_chunks=prefer_table_chunks,
        )
        logger.info(
            "retrieval_arm_counts",
            extra={
                "retriever_dense_count": len(semantic_results),
                "retriever_keyword_count": len(keyword_results),
                "retriever_fused_count": len(fused),
            },
        )
        return fused

    async def _keyword_search(
        self,
        query: str,
        filters: Optional[Dict[str, str]],
        k: int,
    ) -> List[VectorStoreResult]:
        corpus = await self._vector_store.fetch_all(filters=filters, limit=max(k * 20, 150))
        if not corpus:
            return []

        corpus_ids = tuple(item.id for item in corpus)
        if self._bm25_index is None or self._bm25_corpus_ids != corpus_ids:
            tokenized = [self._tokenize_ordered(self._searchable_text(item)) for item in corpus]
            self._bm25_index = BM25Okapi(tokenized)
            self._bm25_corpus_ids = corpus_ids

        scores = self._bm25_index.get_scores(self._tokenize_ordered(query))
        ranked = sorted(zip(corpus, scores), key=lambda item: item[1], reverse=True)
        return [
            VectorStoreResult(
                id=result.id,
                score=float(score),
                metadata=result.metadata,
                text=result.text or str(result.metadata.get("text") or ""),
            )
            for result, score in ranked[:k]
            if score > 0
        ]

    async def _naive_keyword_search(
        self,
        query: str,
        filters: Optional[Dict[str, str]],
        k: int,
        prefer_table_chunks: bool = False,
    ) -> List[VectorStoreResult]:
        corpus = await self._vector_store.fetch_all(filters=filters, limit=max(k * 20, 200))
        if not corpus:
            return []

        query_tokens = self._tokenize(query)
        ordered_query_tokens = self._tokenize_ordered(query)
        query_phrases = self._query_phrases(query)
        if not query_tokens:
            return []

        ranked: List[VectorStoreResult] = []
        for item in corpus:
            text = self._searchable_text(item)
            lowered = text.lower()
            doc_tokens = self._tokenize(text)
            overlap = len(query_tokens & doc_tokens)
            if overlap <= 0 and not any(phrase in lowered for phrase in query_phrases):
                continue

            phrase_hits = sum(1 for phrase in query_phrases if phrase in lowered)
            ordered_hits = sum(1 for token in ordered_query_tokens if token in lowered)
            metadata_boost = self._metadata_keyword_boost(
                item,
                ordered_query_tokens,
                prefer_table_chunks=prefer_table_chunks,
            )
            score = (
                (overlap / max(len(query_tokens), 1))
                + (phrase_hits * 0.35)
                + (ordered_hits / max(len(ordered_query_tokens), 1) * 0.15)
                + metadata_boost
            )
            ranked.append(
                VectorStoreResult(
                    id=item.id,
                    score=float(score),
                    metadata=item.metadata,
                    text=text,
                )
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:k]

    def _fuse_rankings(
        self,
        semantic_results: List[VectorStoreResult],
        keyword_results: List[VectorStoreResult],
        k: int,
        semantic_weight: float,
        keyword_weight: float,
        *,
        prefer_table_chunks: bool = False,
    ) -> List[VectorStoreResult]:
        fused_scores: dict[str, float] = defaultdict(float)
        item_lookup: dict[str, VectorStoreResult] = {}
        semantic_score_map = {item.id: float(item.score) for item in semantic_results}
        keyword_score_map = {item.id: float(item.score) for item in keyword_results}
        for weight, ranked in ((semantic_weight, semantic_results), (keyword_weight, keyword_results)):
            for rank, item in enumerate(ranked, start=1):
                fused_scores[item.id] += weight * (1.0 / (rank + 60))
                item_lookup[item.id] = item

        fused = sorted(
            [
                self._build_fused_result(
                    item_lookup[item_id],
                    fused_score=score,
                    semantic_score=semantic_score_map.get(item_id, 0.0),
                    keyword_score=keyword_score_map.get(item_id, 0.0),
                    prefer_table_chunks=prefer_table_chunks,
                )
                for item_id, score in fused_scores.items()
            ],
            key=lambda item: item.score,
            reverse=True,
        )
        logger.info(
            "retrieval_fused_top_results",
            extra={
                "result_count": min(len(fused), k),
                "top_ids": [item.id for item in fused[: min(k, 5)]],
            },
        )
        return fused[:k]

    def _build_fused_result(
        self,
        base_item: VectorStoreResult,
        *,
        fused_score: float,
        semantic_score: float,
        keyword_score: float,
        prefer_table_chunks: bool,
    ) -> VectorStoreResult:
        metadata = dict(base_item.metadata or {})
        metadata["_fusion_score"] = float(fused_score)
        metadata["_semantic_score"] = float(metadata.get("_semantic_score", semantic_score))
        metadata["_keyword_score"] = float(keyword_score)

        relevance_score = max(
            float(metadata.get("_relevance_score", 0.0)),
            float(metadata.get("_semantic_score", 0.0)),
            float(keyword_score),
        )
        if keyword_score > 0 and semantic_score > 0:
            relevance_score = max(relevance_score, min(1.0, (semantic_score * 0.7) + (keyword_score * 0.3)))
        if prefer_table_chunks and self._is_table_chunk(metadata):
            relevance_score = min(1.0, relevance_score + 0.08)
        metadata["_relevance_score"] = relevance_score

        return VectorStoreResult(
            id=base_item.id,
            score=relevance_score,
            metadata=metadata,
            text=base_item.text,
        )

    def _tokenize(self, value: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", (value or "").lower())
            if len(token) > 1
        }

    def _tokenize_ordered(self, value: str) -> List[str]:
        return [
            token
            for token in re.findall(r"[a-z0-9]+", (value or "").lower())
            if len(token) > 1
        ]

    def _query_phrases(self, query: str) -> List[str]:
        ordered = self._tokenize_ordered(query)
        phrases: List[str] = []
        max_len = min(4, len(ordered))
        for size in range(max_len, 1, -1):
            for start in range(0, len(ordered) - size + 1):
                phrases.append(" ".join(ordered[start : start + size]))
        return phrases

    def _metadata_keyword_boost(
        self,
        item: VectorStoreResult,
        query_tokens: List[str],
        *,
        prefer_table_chunks: bool = False,
    ) -> float:
        metadata = item.metadata or {}
        haystacks = [
            str(metadata.get("file_name") or "").lower(),
            str(metadata.get("section_title") or "").lower(),
            str(metadata.get("sheet_name") or "").lower(),
            str(metadata.get("table_name") or "").lower(),
        ]
        boost = 0.0
        for token in query_tokens:
            if not token:
                continue
            if any(token in haystack for haystack in haystacks):
                boost += 0.08
        if prefer_table_chunks and self._is_table_chunk(metadata):
            boost += 0.12
        return min(boost, 0.32)

    def _is_table_chunk(self, metadata: Dict[str, object]) -> bool:
        block_type = str(
            metadata.get("content_block_type") or metadata.get("block_type") or ""
        ).strip().lower()
        return block_type in set(QueryFilterBuilder.table_block_types()) or bool(
            metadata.get("table_context_preserved")
        )

    def _searchable_text(self, item: VectorStoreResult) -> str:
        metadata = item.metadata or {}
        columns = metadata.get("columns") or []
        if isinstance(columns, list):
            columns_text = " ".join(str(column) for column in columns if column)
        else:
            columns_text = str(columns or "")
        parts = [
            item.text or metadata.get("text") or "",
            metadata.get("file_name") or "",
            metadata.get("section_title") or "",
            metadata.get("sheet_name") or "",
            metadata.get("folder") or "",
            metadata.get("blob_path") or "",
            metadata.get("source") or "",
            metadata.get("table_name") or "",
            metadata.get("content_type") or "",
            columns_text,
        ]
        return " ".join(str(part) for part in parts if part)
