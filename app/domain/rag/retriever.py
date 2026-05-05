from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from app.core.settings import get_settings
from app.domain.rag.hybrid_fusion import HybridFusion
from app.domain.rag.keyword_retriever import KeywordRetriever
from app.domain.rag.models import RetrievedDocument
from app.domain.rag.query_filter_builder import QueryFilterBuilder
from app.domain.rag.query_rewriter import QueryRewriter
from app.domain.rag.reranker import Reranker
from app.domain.rag.rerankers.factory import RerankerFactory
from app.infrastructure.embeddings.base import BaseEmbeddings
from app.infrastructure.llm.base import BaseLLM
from app.infrastructure.vector_store.base import BaseVectorStore, VectorStoreResult

logger = logging.getLogger(__name__)


class Retriever:
    """
    Step 7 Retriever:
    - query rewriting
    - dense retrieval
    - metadata-aware filtered retrieval
    - lexical retrieval
    - hybrid fusion
    - reranking
    - fallback to unfiltered search
    """

    def __init__(
        self,
        embeddings: BaseEmbeddings,
        store: BaseVectorStore,
        filter_builder: QueryFilterBuilder | None = None,
        query_rewriter: QueryRewriter | None = None,
        keyword_retriever: KeywordRetriever | None = None,
        hybrid_fusion: HybridFusion | None = None,
        reranker: Reranker | None = None,
        llm: BaseLLM | None = None,
        enable_query_rewrite: bool = True,
        max_rewritten_queries: int = 3,
    ) -> None:
        settings = get_settings()
        self._embeddings = embeddings
        self._store = store
        self._filter_builder = filter_builder or QueryFilterBuilder()
        self._query_rewriter = query_rewriter
        self._keyword_retriever = keyword_retriever
        self._hybrid_fusion = hybrid_fusion or HybridFusion()
        self._reranker = reranker or RerankerFactory.create(
            reranker_type=settings.reranker_type,
            llm=llm,
        )
        self._enable_query_rewrite = enable_query_rewrite
        self._max_rewritten_queries = max(1, max_rewritten_queries)

    async def retrieve(
        self,
        query: str,
        k: int = 8,
        filters: Optional[Dict[str, Any]] = None,
        conversation_history: list[dict] | None = None,
    ) -> List[RetrievedDocument]:
        if not query or not query.strip():
            logger.warning("empty_query", extra={"component": "Retriever"})
            return []

        query = self._normalize_query(query)
        logger.info("query_received", extra={"component": "Retriever", "query": query})

        query_filters = await self._filter_builder.build(query)
        active_filters = self._merge_filters(filters, query_filters)
        logger.info(
            "filters_resolved",
            extra={"component": "Retriever", "filters": active_filters},
        )

        queries = [query]
        if self._enable_query_rewrite and self._query_rewriter is not None:
            rewrite_result = await self._query_rewriter.rewrite(
                query,
                conversation_history=conversation_history,
            )
            queries = rewrite_result.rewritten_queries[: self._max_rewritten_queries + 1]

        logger.info(
            "query_variants_ready",
            extra={"component": "Retriever", "query_variants": queries},
        )

        dense_ranked_lists: List[List[RetrievedDocument]] = []
        for q in queries:
            dense_docs = await self._dense_retrieve_with_fallback(
                query=q,
                k=max(k * 2, 10),
                filters=active_filters,
                fallback_filters=filters,
            )
            logger.info(
                "dense_retrieval_completed",
                extra={"component": "Retriever", "query": q, "dense_doc_count": len(dense_docs)},
            )
            if dense_docs:
                dense_ranked_lists.append(dense_docs)

        lexical_docs: List[RetrievedDocument] = []
        if self._keyword_retriever is not None:
            try:
                lexical_map: Dict[str, RetrievedDocument] = {}
                for q in queries:
                    docs = await self._keyword_retriever.retrieve(
                        query=q,
                        k=max(k * 2, 10),
                        filters=active_filters,
                    )
                    for doc in docs:
                        existing = lexical_map.get(doc.id)
                        if existing is None or doc.score > existing.score:
                            lexical_map[doc.id] = doc

                lexical_docs = sorted(
                    lexical_map.values(),
                    key=lambda d: d.score,
                    reverse=True,
                )
            except Exception as exc:
                logger.warning(
                    "keyword_retrieval_failed",
                    extra={"component": "Retriever", "error": str(exc), "query": query},
                    exc_info=True,
                )

        logger.info(
            "lexical_retrieval_completed",
            extra={"component": "Retriever", "lexical_doc_count": len(lexical_docs)},
        )

        ranked_lists = list(dense_ranked_lists)
        if lexical_docs:
            ranked_lists.append(lexical_docs)

        logger.info(
            "fusion_inputs_ready",
            extra={"component": "Retriever", "ranked_list_count": len(ranked_lists)},
        )

        if not ranked_lists:
            logger.info("no_results_after_retrieval", extra={"component": "Retriever"})
            return []

        fused_docs = self._hybrid_fusion.fuse(ranked_lists, dense_list_count=len(dense_ranked_lists))
        logger.info(
            "fusion_completed",
            extra={"component": "Retriever", "fused_doc_count": len(fused_docs)},
        )
        logger.info(
            "retrieval_arm_counts",
            extra={
                "component": "Retriever",
                "retriever_dense_count": sum(len(items) for items in dense_ranked_lists),
                "retriever_keyword_count": len(lexical_docs),
                "retriever_fused_count": len(fused_docs),
            },
        )

        reranked_docs = await self._reranker.rerank(
            query=query,
            docs=fused_docs,
            top_k=max(k * 2, 10),
        )
        reranked_docs = self._deduplicate(reranked_docs)
        reranked_docs = reranked_docs[:k]

        logger.info(
            "rerank_completed",
            extra={"component": "Retriever", "final_result_count": len(reranked_docs)},
        )
        return reranked_docs

    async def _dense_retrieve_with_fallback(
        self,
        query: str,
        k: int,
        filters: Optional[Dict[str, Any]],
        fallback_filters: Optional[Dict[str, Any]],
    ) -> List[RetrievedDocument]:
        try:
            query_vec = await self._embeddings.embed_query(query)
        except Exception as exc:
            logger.error(
                "query_embedding_failed",
                extra={"component": "Retriever", "query": query, "error": str(exc)},
            )
            return []

        filtered_docs: List[RetrievedDocument] = []
        if filters:
            filtered_docs = await self._search_and_postprocess(
                query_vec=query_vec,
                k=k,
                filters=filters,
            )
            if len(filtered_docs) >= self._filter_builder.minimum_filtered_results():
                return filtered_docs

            logger.info(
                "filtered_results_insufficient",
                extra={
                    "component": "Retriever",
                    "query": query,
                    "filtered_doc_count": len(filtered_docs),
                },
            )

        return await self._search_and_postprocess(
            query_vec=query_vec,
            k=k,
            filters=fallback_filters,
        )

    async def _search_and_postprocess(
        self,
        query_vec: List[float],
        k: int,
        filters: Optional[Dict[str, Any]],
    ) -> List[RetrievedDocument]:
        try:
            results: List[VectorStoreResult] = await self._store.similarity_search(
                query_embedding=query_vec,
                k=max(k, 10),
                filters=filters,
            )
        except Exception as exc:
            logger.error(
                "vector_search_failed",
                extra={"component": "Retriever", "error": str(exc)},
            )
            return []

        if not results:
            return []

        docs = self._map_results(results)
        docs = self._filter_low_scores(docs)
        docs = self._deduplicate(docs)
        return docs[:k]

    def _normalize_query(self, query: str) -> str:
        return " ".join(query.strip().split())

    def _merge_filters(
        self,
        external_filters: Optional[Dict[str, Any]],
        query_filters: Optional[Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        if external_filters and query_filters:
            return {"$and": [external_filters, query_filters]}
        return external_filters or query_filters

    def _map_results(self, results: List[VectorStoreResult]) -> List[RetrievedDocument]:
        docs: List[RetrievedDocument] = []

        for result in results:
            metadata = result.metadata or {}
            text = (
                metadata.get("text")
                or metadata.get("content")
                or metadata.get("chunk_text")
                or ""
            )

            if not text.strip():
                continue

            docs.append(
                RetrievedDocument(
                    id=result.id,
                    score=float(result.score),
                    text=text,
                    metadata=metadata,
                )
            )

        return docs

    def _filter_low_scores(
        self,
        docs: List[RetrievedDocument],
        threshold: float = 0.20,
    ) -> List[RetrievedDocument]:
        return [doc for doc in docs if doc.score >= threshold]

    def _deduplicate(self, docs: List[RetrievedDocument]) -> List[RetrievedDocument]:
        seen = set()
        unique_docs: List[RetrievedDocument] = []

        for doc in docs:
            key = (
                doc.metadata.get("source"),
                doc.metadata.get("chunk_index"),
                doc.id,
            )
            if key in seen:
                continue
            seen.add(key)
            unique_docs.append(doc)

        return unique_docs
