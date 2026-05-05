from __future__ import annotations

import json
import logging
import re
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, Field

from app.core.config_loader import load_yaml_configs
from app.core.prompt_loader import PromptLoader
from app.core.settings import get_settings
from app.domain.rag.document_models import ParsedDocument
from app.domain.rag.metadata_cleaner import RetrievalMetadataCleaner
from app.domain.schemas.citation_schema import Citation
from app.domain.services.personalization_service import ResponsePersonalizationService
from app.domain.services.context_compressor import ContextCompressor
from app.domain.services.reranker import Reranker
from app.infrastructure.cache.cache_manager import CacheManager
from app.infrastructure.cache.semantic_cache import SemanticCache
from app.infrastructure.embeddings.base import BaseEmbeddings
from app.infrastructure.llm.base import BaseLLM
from app.infrastructure.storage.base import BaseStorageProvider
from app.infrastructure.vector_store.base import BaseVectorStore, VectorStoreResult
from app.infrastructure.vector_store.hybrid_retriever import HybridRetriever
from app.observability.token_usage import (
    llm_request_token_budget,
    message_token_count,
    token_count,
    truncate_if_needed,
)

if TYPE_CHECKING:
    from app.infrastructure.parsers.parser_factory import ParserFactory

logger = logging.getLogger(__name__)


class RAGAnswer(BaseModel):
    answer: str
    sources: List[Citation] = Field(default_factory=list)
    confidence: float
    has_answer: bool
    cache_hit: bool = False
    semantic_match_score: Optional[float] = None
    latency_improvement_ms: float = 0.0
    fallback_reason: Optional[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)


class RagService:
    """RAG service with retrieval hardening, no-answer handling, and org-scoped caching."""

    def __init__(
        self,
        embeddings: BaseEmbeddings,
        vector_store: BaseVectorStore,
        llm: BaseLLM,
        cache_manager: CacheManager | None = None,
        reranker: Reranker | None = None,
        compressor: ContextCompressor | None = None,
        hybrid_retriever: HybridRetriever | None = None,
        storage_provider: BaseStorageProvider | None = None,
        parser_factory: ParserFactory | None = None,
    ) -> None:
        self._embeddings = embeddings
        self._vector_store = vector_store
        self._llm = llm
        self._cache = cache_manager
        self._reranker = reranker or Reranker(llm=llm)
        self._compressor = compressor or ContextCompressor(llm=llm)
        self._hybrid_retriever = hybrid_retriever or HybridRetriever(vector_store)
        self._storage_provider = storage_provider
        self._parser_factory = parser_factory
        self._settings = get_settings()
        self._semantic_cache = SemanticCache(cache_manager, embeddings) if cache_manager else None
        self._metadata_cleaner = RetrievalMetadataCleaner()
        self._personalization_service = ResponsePersonalizationService()
        self._metadata_dimensions = self._load_metadata_dimensions()
        self._default_retrieval_filters = self._load_default_retrieval_filters()

    async def answer(
        self,
        query: str,
        *,
        org_id: str | None = None,
        user_id: str | None = None,
        session_context: Optional[Dict[str, Any]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> RAGAnswer:
        """Backward-compatible answer entry point."""

        return await self.get_rag_answer(
            query=query,
            org_id=org_id or "",
            user_id=user_id or "",
            session_context=session_context,
            filters=filters,
        )

    async def get_rag_answer(
        self,
        query: str,
        org_id: str,
        user_id: str,
        session_context: Optional[Dict[str, Any]] = None,
        filters: Optional[Dict[str, Any]] = None,
    ) -> RAGAnswer:
        """Run cache lookup, retrieval, reranking, compression, generation, and cache writeback."""
        started_at = time.perf_counter()
        session_context = session_context or {}
        follow_up = session_context.get("follow_up") or {}
        effective_query = str(follow_up.get("effective_query") or query).strip() or query
        cache_scope = self._semantic_cache_scope(org_id=org_id, user_id=user_id)
        context_signature = self._context_signature(session_context)
        semantic_cache_allowed = self._semantic_cache_enabled_for_request(org_id=org_id)

        if self._semantic_cache and self._settings.semantic_cache_enabled and semantic_cache_allowed:
            cached = await self._semantic_cache.lookup(
                query=effective_query,
                scope=cache_scope,
                context_signature=context_signature,
            )
            if cached.hit and cached.entry:
                logger.info(
                    "rag_semantic_cache_hit",
                    extra={
                        "scope": cache_scope,
                        "semantic_match_score": cached.semantic_match_score,
                        "validation_score": cached.validation_score,
                        "semantic_debug": cached.debug,
                    },
                )
                payload = RAGAnswer(**(cached.entry.get("response_payload") or {}))
                payload.cache_hit = True
                payload.semantic_match_score = cached.semantic_match_score
                payload.latency_improvement_ms = cached.latency_improvement_ms
                payload.metrics = {
                    "semantic_cache": {
                        "hit": True,
                        "semantic_match_score": cached.semantic_match_score,
                        "validation_score": cached.validation_score,
                        "latency_improvement_ms": cached.latency_improvement_ms,
                        "tokens_saved": cached.tokens_saved,
                        "fallback_reason": None,
                        "semantic_debug": cached.debug,
                    }
                }
                return payload

            logger.info(
                "rag_semantic_cache_miss",
                extra={
                    "scope": cache_scope,
                    "semantic_match_score": cached.semantic_match_score,
                    "validation_score": cached.validation_score,
                    "fallback_reason": cached.fallback_reason if self._semantic_cache else "disabled",
                    "semantic_debug": cached.debug,
                },
            )
        elif self._semantic_cache and self._settings.semantic_cache_enabled and not semantic_cache_allowed:
            logger.info(
                "semantic_cache_skipped_no_org",
                extra={"query": effective_query, "user_id": user_id},
            )

        rewritten_query, _changed = await self.maybe_rewrite_query(
            effective_query,
            session_context=session_context,
        )
        query_analysis = await self.analyze_retrieval_query(rewritten_query, session_context or {})
        active_filters = {
            **self._default_retrieval_filters,
            **query_analysis.get("filters", {}),
            **(filters or {}),
        }
        retrieval_query = str(query_analysis.get("expanded_query") or rewritten_query).strip() or rewritten_query
        query_anchors = query_analysis.get("anchors", [])

        query_embedding = await self._embeddings.embed_query(retrieval_query)
        retrieval_k = max(
            self._settings.rag_min_retrieval_k,
            self._settings.rag_max_context_docs * self._settings.rag_retrieval_multiplier,
        )

        retrieved = await self._hybrid_retriever.retrieve(
            query=retrieval_query,
            query_embedding=query_embedding,
            filters={k: v for k, v in active_filters.items() if v != "latest"},
            k=retrieval_k,
        )
        self._log_retrieval_results("initial", retrieval_query, retrieved)
        relaxed_filters = self._relax_retrieval_filters(active_filters)
        if not retrieved and relaxed_filters:
            retrieved = await self._hybrid_retriever.retrieve(
                query=retrieval_query,
                query_embedding=query_embedding,
                filters=relaxed_filters,
                k=retrieval_k,
            )
            self._log_retrieval_results("relaxed_filters", retrieval_query, retrieved)
        if not retrieved and active_filters:
            retrieved = await self._hybrid_retriever.retrieve(
                query=retrieval_query,
                query_embedding=query_embedding,
                filters=None,
                k=retrieval_k,
            )
            self._log_retrieval_results("unfiltered", retrieval_query, retrieved)
        if active_filters.get("version") == "latest":
            retrieved = await self.retrieve_with_version_preference(query_embedding, filters=active_filters, k=retrieval_k)
            self._log_retrieval_results("latest_version", retrieval_query, retrieved)

        if not retrieved and retrieval_query != rewritten_query:
            retrieved = await self._hybrid_retriever.retrieve(
                query=rewritten_query,
                query_embedding=await self._embeddings.embed_query(rewritten_query),
                filters=None,
                k=retrieval_k,
            )
            self._log_retrieval_results("rewritten_query", rewritten_query, retrieved)

        if not retrieved:
            return self._no_answer(
                query,
                "no_chunks_retrieved",
                0.0,
                cache_fallback_reason="no_chunks_retrieved",
                org_id=org_id,
                retrieval_result_count=0,
            )

        retrieved = await self._hydrate_retrieved_content(retrieved)
        retrieved = self._prefer_latest_chunks(retrieved)
        retrieved = self._prefer_query_anchored_chunks(retrieved, query_anchors)
        retrieved = self._prefer_metadata_matches(retrieved, retrieval_query)
        max_score = max(self._result_relevance_score(item) for item in retrieved)
        relevance_threshold = self._effective_relevance_threshold(effective_query, retrieved)
        if max_score < relevance_threshold and not self._has_strong_lexical_signal(effective_query, retrieved, query_anchors):
            return self._no_answer(
                query,
                "low_relevance_scores",
                max_score,
                sources=self._build_citations(retrieved[: self._settings.rag_max_context_docs]),
                cache_fallback_reason="low_relevance_scores",
                org_id=org_id,
                retrieval_result_count=len(retrieved),
            )

        merged = self.merge_adjacent_chunks(retrieved)
        context_doc_limit = self._context_doc_limit(merged)
        reranked = await self._reranker.rerank(rewritten_query, merged, top_n=context_doc_limit)
        reranked = self._prefer_latest_chunks(reranked)
        reranked = self._prefer_query_anchored_chunks(reranked, query_anchors)
        reranked = self._prefer_metadata_matches(reranked, retrieval_query)
        compression_budget = (
            self._settings.rag_structured_compression_tokens
            if self._contains_structured_content(reranked)
            else self._settings.rag_default_compression_tokens
        )
        compressed = await self._compressor.compress(rewritten_query, reranked, max_tokens=compression_budget)
        compressed = self._prefer_latest_chunks(compressed)
        compressed = self._prefer_query_anchored_chunks(compressed, query_anchors)
        compressed = self._prefer_metadata_matches(compressed, retrieval_query)[:context_doc_limit]
        self._log_retrieval_results("final_context", rewritten_query, compressed)
        if not compressed:
            return self._no_answer(
                query,
                "empty_final_context",
                max_score,
                cache_fallback_reason="empty_final_context",
                org_id=org_id,
                retrieval_result_count=len(retrieved),
            )
        answer_text = await self._generate_grounded_answer(
            rewritten_query,
            compressed,
            response_profile=session_context.get("response_profile"),
        )

        if answer_text.strip().startswith("NO_ANSWER_FOUND"):
            return self._no_answer(
                query,
                "llm_uncertainty_detection",
                max_score,
                sources=self._build_citations(compressed),
                cache_fallback_reason="llm_uncertainty_detection",
                org_id=org_id,
                retrieval_result_count=len(compressed),
            )

        grounding = await self.verify_answer_grounded(
            answer_text,
            [item.text or item.metadata.get("text", "") for item in compressed],
        )
        overlap_support = self._answer_has_direct_context_overlap(answer_text, compressed)
        grounding_threshold = (
            self._settings.rag_structured_grounding_threshold
            if self._contains_structured_content(compressed)
            else self._settings.rag_grounding_threshold
        )
        if grounding < grounding_threshold and not overlap_support:
            return self._no_answer(
                query,
                "grounding_verification_failed",
                max_score,
                cache_fallback_reason="grounding_verification_failed",
                org_id=org_id,
                retrieval_result_count=len(compressed),
            )

        if overlap_support:
            grounding = max(grounding, self._settings.rag_overlap_grounding_floor)

        confidence = round(min(1.0, max_score * grounding), 3)
        citations = self._dedupe_citations([self._citation_from_chunk(item) for item in compressed])
        result = RAGAnswer(
            answer=answer_text.strip(),
            sources=citations,
            confidence=confidence,
            has_answer=True,
            cache_hit=False,
            semantic_match_score=None,
            fallback_reason=None,
            metrics={
                "semantic_cache": {
                    "hit": False,
                    "semantic_match_score": 0.0,
                    "validation_score": 0.0,
                    "latency_improvement_ms": 0.0,
                    "fallback_reason": None,
                },
                "retrieval": {
                    "effective_query": effective_query,
                    "rewritten_query": rewritten_query,
                    "retrieval_query": retrieval_query,
                    "result_count": len(compressed),
                },
            },
        )

        if (
            self._semantic_cache
            and self._settings.semantic_cache_enabled
            and semantic_cache_allowed
            and confidence >= self._settings.semantic_cache_min_store_confidence
        ):
            await self._semantic_cache.store(
                query=effective_query,
                scope=cache_scope,
                response_payload=result.model_dump(),
                generation_latency_ms=(time.perf_counter() - started_at) * 1000.0,
                context_signature=context_signature,
            )
        return result

    async def _hydrate_retrieved_content(
        self,
        results: List[VectorStoreResult],
    ) -> List[VectorStoreResult]:
        # Retrieval already returns the right metadata; this backfills usable text when a
        # store/provider only returns blob paths or document identifiers instead of chunks.
        if not results:
            return results
        if not self._settings.source_hydration_enabled:
            return results

        hydrated: List[VectorStoreResult] = []
        parsed_documents: "OrderedDict[str, ParsedDocument | None]" = OrderedDict()

        for item in results:
            if not self._chunk_needs_hydration(item):
                hydrated.append(item)
                continue

            replacement_text, hydration_source = await self._hydrate_result_text(
                item,
                parsed_documents=parsed_documents,
            )
            logger.info(
                "rag_hydration_result",
                extra={
                    "chunk_id": item.id,
                    "source": self._primary_candidate_source(item.metadata),
                    "rag_hydration_source": hydration_source,
                },
            )
            if not replacement_text:
                hydrated.append(item)
                continue

            metadata = dict(item.metadata or {})
            metadata["text"] = replacement_text
            hydrated.append(
                VectorStoreResult(
                    id=item.id,
                    score=item.score,
                    metadata=metadata,
                    text=replacement_text,
                )
            )

        return hydrated

    async def _hydrate_result_text(
        self,
        item: VectorStoreResult,
        *,
        parsed_documents: "OrderedDict[str, ParsedDocument | None]",
    ) -> tuple[str, str]:
        if self._storage_provider is None or self._parser_factory is None:
            return self._chunk_text(item), "chunk_fallback"

        for source in self._candidate_document_sources(item.metadata):
            parsed_document = parsed_documents.get(source)
            if source not in parsed_documents:
                try:
                    payload = await self._storage_provider.download_document(source)
                    parser_metadata = dict(item.metadata or {})
                    parser_metadata["source"] = source
                    parsed_document = self._parser_factory.parse(payload, parser_metadata)
                except Exception as exc:
                    logger.exception(
                        "rag_context_hydration_failed",
                        extra={"source": source, "chunk_id": item.id, "error": str(exc)},
                    )
                    parsed_document = None
                self._remember_parsed_document(parsed_documents, source, parsed_document)

            if parsed_document is None:
                continue

            hydrated_text = self._extract_text_from_parsed_document(
                parsed_document,
                item.metadata or {},
            )
            if hydrated_text:
                logger.info(
                    "rag_context_hydrated",
                    extra={"source": source, "chunk_id": item.id},
                )
                return hydrated_text, "hydrated"

        return self._chunk_text(item), "chunk_fallback"

    def _extract_text_from_parsed_document(
        self,
        parsed_document: ParsedDocument,
        metadata: Dict[str, Any],
    ) -> str:
        direct_matches: List[str] = []
        nearby_matches: List[str] = []

        target_page = self._safe_int(metadata.get("page_number"))
        target_sheet = self._normalize_reference_value(metadata.get("sheet_name"))
        target_section = self._normalize_reference_value(metadata.get("section_title"))
        target_table = self._normalize_reference_value(metadata.get("table_name"))
        target_row_start = self._safe_int(metadata.get("row_start"))
        target_row_end = self._safe_int(metadata.get("row_end"))

        for block in parsed_document.blocks:
            block_text = str(block.text or "").strip()
            if not block_text:
                continue

            block_type = self._normalize_reference_value(
                (block.extra_metadata or {}).get("content_block_type") or block.block_type
            )
            block_table = self._normalize_reference_value(
                (block.extra_metadata or {}).get("table_name") or block.section_title
            )
            block_page = self._safe_int(block.page_number)
            block_sheet = self._normalize_reference_value(block.sheet_name)
            block_section = self._normalize_reference_value(block.section_title)

            same_page = target_page is not None and block_page == target_page
            same_sheet = bool(target_sheet and block_sheet == target_sheet)
            same_section = bool(
                target_section
                and block_section
                and (target_section in block_section or block_section in target_section)
            )
            same_table = bool(
                target_table
                and block_table
                and (target_table == block_table or target_table in block_table or block_table in target_table)
            )
            overlapping_rows = self._rows_overlap(
                target_row_start=target_row_start,
                target_row_end=target_row_end,
                block_row_start=self._safe_int(block.row_start),
                block_row_end=self._safe_int(block.row_end),
            )

            if same_table or overlapping_rows:
                direct_matches.append(block_text)
                continue

            if target_table and "table" in block_type and same_page:
                direct_matches.append(block_text)
                continue

            if same_page or same_sheet or same_section:
                nearby_matches.append(block_text)

        selected = direct_matches + nearby_matches if direct_matches else nearby_matches
        if selected:
            return "\n\n".join(OrderedDict.fromkeys(selected))
        return str(parsed_document.text or "").strip()

    def _candidate_document_sources(self, metadata: Dict[str, Any]) -> List[str]:
        candidates: List[str] = []
        for key in ("blob_path", "source"):
            value = str((metadata or {}).get(key) or "").strip()
            if value and value not in candidates:
                candidates.append(value)
        return candidates

    def _chunk_needs_hydration(self, item: VectorStoreResult) -> bool:
        body = self._chunk_text(item)
        if not body:
            return True

        metadata = item.metadata or {}
        references = {
            self._normalize_reference_value(metadata.get("source")),
            self._normalize_reference_value(metadata.get("blob_path")),
            self._normalize_reference_value(metadata.get("file_name")),
            self._normalize_reference_value(metadata.get("section_title")),
            self._normalize_reference_value(metadata.get("table_name")),
        }
        normalized_body = self._normalize_reference_value(body)
        if normalized_body and normalized_body in references:
            return True

        if self._looks_like_path_reference(body):
            return True
        return False

    def _chunk_text(self, item: VectorStoreResult) -> str:
        return str(item.text or (item.metadata or {}).get("text") or "").strip()

    def _looks_like_path_reference(self, value: str) -> bool:
        text = str(value or "").strip()
        if not text or len(text) > 260:
            return False
        normalized = text.replace("\\", "/").lower()
        return bool(
            ("/" in normalized or "\\" in text or normalized.startswith("http"))
            and re.search(r"\.(pdf|doc|docx|ppt|pptx|xls|xlsx|csv|tsv|txt|md|json|xml|html?)$", normalized)
        )

    def _rows_overlap(
        self,
        *,
        target_row_start: int | None,
        target_row_end: int | None,
        block_row_start: int | None,
        block_row_end: int | None,
    ) -> bool:
        if target_row_start is None or block_row_start is None:
            return False
        target_end = target_row_end if target_row_end is not None else target_row_start
        block_end = block_row_end if block_row_end is not None else block_row_start
        return max(target_row_start, block_row_start) <= min(target_end, block_end)

    def _safe_int(self, value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _normalize_reference_value(self, value: Any) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip().lower()

    def _context_doc_limit(self, retrieved: List[VectorStoreResult]) -> int:
        base_limit = max(4, int(self._settings.rag_max_context_docs))
        if self._contains_structured_content(retrieved):
            return max(base_limit, 6)
        return max(base_limit, 5)

    def _log_retrieval_results(
        self,
        stage: str,
        query: str,
        results: List[VectorStoreResult],
    ) -> None:
        preview = []
        for item in results[: self._settings.rag_log_preview_limit]:
            preview.append(
                {
                    "id": item.id,
                    "score": round(self._result_relevance_score(item), 4),
                    "file_name": item.metadata.get("file_name"),
                    "section_title": item.metadata.get("section_title"),
                    "page_number": item.metadata.get("page_number"),
                    "sheet_name": item.metadata.get("sheet_name"),
                    "row_start": item.metadata.get("row_start"),
                    "row_end": item.metadata.get("row_end"),
                }
            )
        logger.info(
            "rag_retrieval_stage",
            extra={
                "stage": stage,
                "query": query,
                "result_count": len(results),
                "preview": preview,
            },
        )

    def _prefer_metadata_matches(
        self,
        candidates: List[VectorStoreResult],
        query: str,
    ) -> List[VectorStoreResult]:
        query_tokens = self._token_set(query)
        if not query_tokens:
            return candidates

        scored: List[tuple[int, float, VectorStoreResult]] = []
        for item in candidates:
            metadata_tokens = self._token_set(
                " ".join(
                    [
                        str(item.metadata.get("file_name") or ""),
                        str(item.metadata.get("section_title") or ""),
                        str(item.metadata.get("sheet_name") or ""),
                        str(item.metadata.get("table_name") or ""),
                    ]
                )
            )
            metadata_overlap = len(query_tokens & metadata_tokens)
            scored.append((metadata_overlap, self._result_relevance_score(item), item))

        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [item for _, _, item in scored]

    def _has_strong_lexical_signal(
        self,
        query: str,
        retrieved: List[VectorStoreResult],
        anchors: Optional[List[str]] = None,
    ) -> bool:
        if self._top_lexical_overlap(query, retrieved) >= 2:
            return True
        if anchors:
            for item in retrieved[:5]:
                if self._anchor_score(item, anchors) > 0:
                    return True
        query_tokens = self._token_set(query)
        for item in retrieved[:5]:
            metadata_tokens = self._token_set(
                " ".join(
                    [
                        str(item.metadata.get("file_name") or ""),
                        str(item.metadata.get("section_title") or ""),
                        str(item.metadata.get("sheet_name") or ""),
                    ]
                )
            )
            if len(query_tokens & metadata_tokens) >= 1:
                return True
        return False

    def _answer_has_direct_context_overlap(
        self,
        answer: str,
        chunks: List[VectorStoreResult],
    ) -> bool:
        answer_tokens = self._token_set(answer)
        if not answer_tokens:
            return False
        best_overlap = 0
        for item in chunks:
            chunk_tokens = self._token_set(item.text or item.metadata.get("text") or "")
            best_overlap = max(best_overlap, len(answer_tokens & chunk_tokens))
        return best_overlap >= 5

    def _semantic_cache_scope(self, *, org_id: str, user_id: str) -> str:
        if not org_id:
            logger.warning("semantic_cache_missing_org_id", extra={"user_id": user_id or None})
        if org_id:
            return f"org:{org_id}"
        if user_id:
            return f"org:__no_org__:user:{user_id}"
        return "org:__no_org__"

    def _context_signature(self, session_context: Dict[str, Any]) -> str:
        payload = {
            "linked_session_ids": session_context.get("linked_session_ids") or [],
            "response_profile": session_context.get("response_profile") or {},
            "follow_up_anchor": (
                session_context.get("follow_up") or {}
            ).get("anchor_message"),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    async def get_cached_rag_answer(self, org_id: str, query_hash: str) -> dict[str, Any] | None:
        """Read an org-scoped RAG answer from cache."""

        if self._cache is None or not org_id:
            return None
        return await self._cache.get_json(f"cache:rag:org:{org_id}:{query_hash}")

    async def set_cached_rag_answer(self, org_id: str, query_hash: str, answer: dict[str, Any], ttl: int) -> bool:
        """Persist an org-scoped RAG answer into cache."""

        if self._cache is None or not org_id:
            return False
        return await self._cache.set_json(f"cache:rag:org:{org_id}:{query_hash}", answer, ttl_seconds=ttl)

    async def retrieve_with_version_preference(
        self,
        query_embedding: List[float],
        filters: Optional[Dict] = None,
        k: int = 5,
    ) -> List[VectorStoreResult]:
        """Keep only the newest version for each policy family before final ranking."""

        results = await self._vector_store.similarity_search(
            query_embedding=query_embedding,
            k=k * 2,
            filters={key: value for key, value in (filters or {}).items() if key != "version"},
        )

        grouped: dict[tuple[str, str, str], list[VectorStoreResult]] = {}
        for item in results:
            key = (
                str(item.metadata.get("document_key") or ""),
                str(item.metadata.get("policy_type") or ""),
                str(item.metadata.get("region") or ""),
                str(item.metadata.get("department") or ""),
            )
            grouped.setdefault(key, []).append(item)

        filtered: List[VectorStoreResult] = []
        for items in grouped.values():
            winner_doc_id = self._choose_latest_document(items)
            filtered.extend(
                [
                    item
                    for item in items
                    if str(item.metadata.get("parent_doc_id") or item.metadata.get("doc_id") or item.id) == winner_doc_id
                ]
            )

        filtered.sort(key=lambda item: item.score, reverse=True)
        return filtered[:k]

    async def maybe_rewrite_query(
        self,
        query: str,
        session_context: Optional[Dict] = None,
    ) -> Tuple[str, bool]:
        """Rewrite only ambiguous queries, returning the new query and whether it changed."""

        if not self._is_ambiguous_query(query):
            return query, False

        try:
            response = await self._llm.generate(
                prompt=json.dumps({"query": query, "context": (session_context or {}).get("last_turns", [])}),
                system_prompt=(
                    "You are a query rewriter for an enterprise HR/IT policy search engine.\n"
                    "Given a user query and optional conversation context, rewrite the query to be:\n"
                    "- Specific and self-contained (no pronouns like 'it', 'that policy', 'the same')\n"
                    "- Suitable for semantic vector search\n"
                    "- In the same language as the original\n\n"
                    "Only rewrite if the query is ambiguous or contains unresolved references.\n"
                    "If the query is already clear, return it unchanged.\n\n"
                    'Respond with ONLY a JSON object: {"rewritten": "<query>", "changed": true/false}'
                ),
                temperature_override=0.0,
            )
            payload = json.loads(response)
            rewritten = str(payload.get("rewritten") or query).strip() or query
            changed = bool(payload.get("changed")) and rewritten != query
            if changed:
                logger.info("query_rewrite_applied", extra={"original": query, "rewritten": rewritten})
            return rewritten, changed
        except Exception:
            return query, False

    async def analyze_retrieval_query(self, query: str, user_context: Dict[str, Any]) -> Dict[str, Any]:
        """Use the model to derive retrieval hints without keyword routing rules."""

        prompt = {
            "query": query,
            "user_context": {
                "department": user_context.get("department"),
                "last_turns": user_context.get("last_turns", []),
            },
        }
        try:
            response = await self._llm.generate(
                prompt=json.dumps(prompt),
                system_prompt=(
                    "You are preparing retrieval hints for an enterprise policy/document search engine.\n"
                    "Infer only what is directly stated or strongly implied by the query and context.\n"
                    "Do not invent values.\n"
                    "Return ONLY valid JSON with this exact shape:\n"
                    '{'
                    '"expanded_query":"self-contained retrieval query",'
                    '"filters":{"policy_type":null,"region":null,"country":null,"department":null,"version":null},'
                    '"anchors":["short exact phrases or tokens to prefer during ranking"]'
                    '}'
                ),
                response_format={"type": "json_object"},
                temperature_override=0.0,
            )
            payload = json.loads(response)
        except Exception:
            return {"expanded_query": query, "filters": {}, "anchors": []}

        raw_filters = payload.get("filters") or {}
        cleaned_filters = self._normalize_retrieval_filters(raw_filters)
        anchors = [
            str(value).strip().lower()
            for value in (payload.get("anchors") or [])
            if isinstance(value, str) and str(value).strip()
        ]
        anchors = list(OrderedDict.fromkeys(anchors))
        expanded_query = str(payload.get("expanded_query") or query).strip() or query
        return {
            "expanded_query": expanded_query,
            "filters": cleaned_filters,
            "anchors": anchors,
        }

    def merge_adjacent_chunks(self, chunks: List[VectorStoreResult]) -> List[VectorStoreResult]:
        """Merge adjacent chunks from the same document to reduce fragmentation."""

        ordered = sorted(
            chunks,
            key=lambda item: (
                str(item.metadata.get("parent_doc_id") or item.metadata.get("doc_id") or item.id),
                int(item.metadata.get("chunk_index") or 0),
            ),
        )
        merged: List[VectorStoreResult] = []
        for item in ordered:
            if not merged:
                merged.append(item)
                continue
            last = merged[-1]
            same_parent = (last.metadata.get("parent_doc_id") or last.metadata.get("doc_id")) == (
                item.metadata.get("parent_doc_id") or item.metadata.get("doc_id")
            )
            adjacent = int(item.metadata.get("chunk_index") or 0) == int(last.metadata.get("chunk_index") or 0) + 1
            if same_parent and adjacent:
                merged_text = f"{last.text or last.metadata.get('text', '')}\n{item.text or item.metadata.get('text', '')}".strip()
                metadata = dict(last.metadata)
                metadata["text"] = merged_text
                merged[-1] = VectorStoreResult(
                    id=last.id,
                    score=max(last.score, item.score),
                    metadata=metadata,
                    text=merged_text,
                )
            else:
                merged.append(item)
        return merged

    async def verify_answer_grounded(self, answer: str, context_chunks: List[str]) -> float:
        """Return a 0.0-1.0 support score for the answer against the provided context."""

        if not context_chunks:
            return 0.0
        try:
            response = await self._llm.generate(
                prompt=json.dumps({"answer": answer, "context": context_chunks}),
                system_prompt="On a scale of 0 to 1, how well is this answer supported by the provided context? Respond with only a decimal number.",
                temperature_override=0.0,
            )
            return max(0.0, min(1.0, float(str(response).strip())))
        except Exception:
            return self._heuristic_grounding_score(answer, context_chunks)

    async def _generate_grounded_answer(
        self,
        query: str,
        chunks: List[VectorStoreResult],
        *,
        response_profile: Optional[Dict[str, Any]] = None,
    ) -> str:
        prompt_config = PromptLoader.load("rag_grounded_answer")
        personalization_instruction = self._personalization_service.build_instruction(
            response_profile
        )
        system_prompt_template = str(prompt_config.get("system_prompt_template") or "")
        system_prompt = (
            PromptLoader.render(
                system_prompt_template,
                {
                    "personalization_instruction": personalization_instruction,
                },
            ).strip()
            if system_prompt_template
            else None
        )
        context = self._build_prompt_context(
            query=query,
            chunks=chunks,
            prompt_template=self._grounded_user_prompt_template(),
            system_prompt=system_prompt,
        )
        prompt = self._grounded_user_prompt(query=query, context_text=context)
        logger.info(
            "rag_prompt_preview",
            extra={
                "query": query,
                "context_docs": len(chunks),
                "context_preview": context[:2000],
                "prompt_version": prompt_config.get("version"),
            },
        )

        return await self._llm.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature_override=0.0,
        )

    def _grounded_user_prompt_template(self) -> str:
        return (
            "User question:\n{question}\n\n"
            "Context:\n{context_text}\n\n"
            "Provide a grounded answer using only the supplied context."
        )

    def _grounded_user_prompt(self, *, query: str, context_text: str) -> str:
        return PromptLoader.render(
            self._grounded_user_prompt_template(),
            {
                "question": query,
                "context_text": context_text,
            },
        )

    def _build_prompt_context(
        self,
        *,
        query: str,
        chunks: List[VectorStoreResult],
        prompt_template: str,
        system_prompt: str | None,
    ) -> str:
        formatted_chunks: List[str] = []
        for item in chunks:
            block = self._format_context_chunk(item).strip()
            if block:
                formatted_chunks.append(block)
        if not formatted_chunks:
            return ""

        model_name = self._llm_model_name()
        request_budget = llm_request_token_budget(model_name)
        if request_budget <= 0:
            return "\n\n".join(formatted_chunks)

        prompt_without_context = PromptLoader.render(
            prompt_template,
            {
                "question": query,
                "context_text": "",
            },
        )
        overhead_messages = [
            {"role": "system", "content": system_prompt or ""},
            {"role": "user", "content": prompt_without_context},
        ]
        available_context_tokens = request_budget - message_token_count(
            overhead_messages,
            model_name=model_name,
        )
        if available_context_tokens <= 0:
            return ""

        fitted_blocks: List[str] = []
        used_tokens = 0
        for block in formatted_chunks:
            separator = "\n\n" if fitted_blocks else ""
            block_budget = available_context_tokens - used_tokens
            if block_budget <= 0:
                break

            incremental_tokens = token_count(separator + block, model_name=model_name)
            if incremental_tokens <= block_budget:
                fitted_blocks.append(block)
                used_tokens += incremental_tokens
                continue

            truncated_block = truncate_if_needed(
                block,
                max_tokens=block_budget,
                model_name=model_name,
            ).strip()
            if truncated_block:
                fitted_blocks.append(truncated_block)
            break

        return "\n\n".join(fitted_blocks)

    def _llm_model_name(self) -> str:
        resolver = getattr(self._llm, "_resolved_model_name", None)
        if callable(resolver):
            try:
                return str(resolver())
            except Exception:
                pass

        for attr in ("model_name", "deployment", "deployment_name", "model"):
            value = getattr(self._llm, attr, None)
            if value:
                return str(value)
        return self._settings.openai_model

    def _choose_latest_document(self, items: List[VectorStoreResult]) -> str:
        def sort_key(item: VectorStoreResult) -> tuple[Any, Any]:
            version_raw = str(item.metadata.get("version") or "0")
            try:
                version_key: Any = Version(version_raw.lstrip("vV"))
            except InvalidVersion:
                version_key = version_raw
            return (version_key, str(item.metadata.get("effective_date") or ""))

        winner = max(items, key=sort_key)
        return str(winner.metadata.get("parent_doc_id") or winner.metadata.get("doc_id") or winner.id)

    def _citation_from_chunk(self, item: VectorStoreResult) -> Citation:
        cleaned_metadata = self._metadata_cleaner.clean(item.metadata or {})
        snippet = self._metadata_cleaner.snippet(item.text or item.metadata.get("text") or "")
        reference = cleaned_metadata.get("structured_reference") or {}
        relevance_score = self._result_relevance_score(item)
        return Citation(
            source_type="uploaded_document",
            source_id=item.id,
            document_name=item.metadata.get("file_name"),
            page_number=item.metadata.get("page_number"),
            section=item.metadata.get("section_title"),
            row_start=item.metadata.get("row_start"),
            row_end=item.metadata.get("row_end"),
            sheet_name=item.metadata.get("sheet_name"),
            table_name=item.metadata.get("table_name"),
            folder=item.metadata.get("folder"),
            chunk_text=snippet,
            confidence=relevance_score,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            page=str(item.metadata.get("page_number")) if item.metadata.get("page_number") is not None else None,
            snippet=snippet,
            url=item.metadata.get("url"),
            reference=reference or None,
        )

    def _format_context_chunk(self, item: VectorStoreResult) -> str:
        metadata = item.metadata or {}
        location_parts = [
            f"Document: {metadata.get('file_name') or item.id}",
        ]
        location_text = self._metadata_cleaner.location_text(metadata)
        if location_text:
            location_parts.append(location_text)
        body = item.text or metadata.get("text", "")
        return "\n".join(location_parts + [str(body).strip()])

    def _heuristic_grounding_score(self, answer: str, context_chunks: List[str]) -> float:
        answer_tokens = self._token_set(answer)
        if not answer_tokens:
            return 0.0
        best_overlap = 0
        for chunk in context_chunks:
            chunk_tokens = self._token_set(chunk)
            best_overlap = max(best_overlap, len(answer_tokens & chunk_tokens))
        if best_overlap >= 8:
            return 0.7
        if best_overlap >= 5:
            return 0.5
        if best_overlap >= 3:
            return 0.3
        return 0.0

    def _token_set(self, value: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]+", (value or "").lower())
            if len(token) > 1
        }

    def _no_answer(
        self,
        query: str,
        reason: str,
        max_score: float,
        sources: Optional[List[Citation]] = None,
        cache_fallback_reason: Optional[str] = None,
        org_id: str | None = None,
        retrieval_result_count: int = 0,
    ) -> RAGAnswer:
        logger.info(
            "rag_no_answer",
            extra={
                "query": query,
                "reason": reason,
                "max_score": max_score,
                "org_id": org_id,
                "retrieval_result_count": retrieval_result_count,
            },
        )
        citations = sources or []
        return RAGAnswer(
            answer=self._settings.rag_no_answer_message,
            sources=citations,
            confidence=round(max_score, 3) if citations else 0.0,
            has_answer=False,
            cache_hit=False,
            fallback_reason=reason,
            metrics={
                "semantic_cache": {
                    "hit": False,
                    "semantic_match_score": 0.0,
                    "validation_score": 0.0,
                    "latency_improvement_ms": 0.0,
                    "fallback_reason": cache_fallback_reason or reason,
                }
            },
        )

    def _semantic_cache_enabled_for_request(self, *, org_id: str) -> bool:
        if org_id:
            return True
        return not bool(self._settings.semantic_cache_require_org_id)

    def _remember_parsed_document(
        self,
        parsed_documents: "OrderedDict[str, ParsedDocument | None]",
        source: str,
        parsed_document: ParsedDocument | None,
    ) -> None:
        parsed_documents[source] = parsed_document
        parsed_documents.move_to_end(source)
        while len(parsed_documents) > max(1, int(self._settings.source_hydration_cache_size)):
            parsed_documents.popitem(last=False)

    def _primary_candidate_source(self, metadata: Dict[str, Any] | None) -> str | None:
        candidates = self._candidate_document_sources(metadata or {})
        return candidates[0] if candidates else None

    def _normalize_query(self, query: str) -> str:
        lowered = query.lower().strip()
        lowered = re.sub(r"[^\w\s]", " ", lowered)
        return re.sub(r"\s+", " ", lowered).strip()

    def _is_ambiguous_query(self, query: str) -> bool:
        lowered = query.lower()
        return any(token in lowered for token in ("that policy", "same policy", "that one", "same one", "it"))

    def _effective_relevance_threshold(
        self,
        query: str,
        retrieved: List[VectorStoreResult],
    ) -> float:
        base_threshold = min(
            float(self._settings.min_relevance_threshold),
            float(self._settings.rag_min_max_score),
            0.35,
        )
        lexical_overlap = self._top_lexical_overlap(query, retrieved)
        if lexical_overlap >= 2:
            base_threshold = min(base_threshold, 0.2)
        if lexical_overlap >= 4:
            base_threshold = min(base_threshold, 0.16)
        if self._contains_structured_content(retrieved):
            factor = max(0.0, min(1.0, float(self._settings.rag_structured_relevance_factor)))
            return max(0.12, base_threshold * factor)
        return max(0.16, base_threshold)

    def _top_lexical_overlap(self, query: str, retrieved: List[VectorStoreResult]) -> int:
        query_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        best = 0
        for item in retrieved[:3]:
            text = (item.text or item.metadata.get("text") or "").lower()
            doc_tokens = set(re.findall(r"[a-z0-9]+", text))
            best = max(best, len(query_tokens & doc_tokens))
        return best

    def _result_relevance_score(self, item: VectorStoreResult) -> float:
        metadata = item.metadata or {}
        if "_relevance_score" in metadata:
            return float(metadata["_relevance_score"])
        if "_semantic_score" in metadata:
            return float(metadata["_semantic_score"])
        return float(item.score)

    def _relax_retrieval_filters(self, filters: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not filters:
            return None
        relaxed = {
            key: value
            for key, value in filters.items()
            if key not in {"region", "country", "version"}
        }
        if relaxed == filters:
            return None
        return relaxed or None

    def _load_default_retrieval_filters(self) -> Dict[str, Any]:
        rules = load_yaml_configs(self._settings.metadata_rules_path) or {}
        metadata_cfg = rules.get("metadata", {}) if isinstance(rules, dict) else {}
        retrieval_cfg = metadata_cfg.get("retrieval", {}) or {}
        always_apply = retrieval_cfg.get("always_apply", {}) or {}
        return dict(always_apply)

    def _load_metadata_dimensions(self) -> Dict[str, Dict[str, str]]:
        rules = load_yaml_configs(self._settings.metadata_rules_path) or {}
        metadata_cfg = rules.get("metadata", {}) if isinstance(rules, dict) else {}
        dimensions_cfg = metadata_cfg.get("dimensions", {}) or {}
        dimensions: Dict[str, Dict[str, str]] = {}

        for dimension in ("policy_type", "country", "department", "region"):
            aliases = dimensions_cfg.get(dimension, {}).get("aliases", {}) if isinstance(dimensions_cfg.get(dimension), dict) else {}
            dimensions[dimension] = {
                self._normalize_search_value(alias): self._normalize_metadata_token(canonical)
                for alias, canonical in aliases.items()
                if self._normalize_search_value(alias)
            }

        return dimensions

    def _normalize_retrieval_filters(self, raw_filters: Dict[str, Any]) -> Dict[str, str]:
        allowed_filter_keys = {"policy_type", "region", "country", "department", "version"}
        cleaned: Dict[str, str] = {}

        for key, value in (raw_filters or {}).items():
            if key not in allowed_filter_keys or not isinstance(value, str):
                continue

            text_value = value.strip()
            if not text_value:
                continue

            normalized = self._normalize_filter_value(key, text_value)
            if normalized:
                cleaned[key] = normalized

        if "policy_type" not in cleaned and isinstance((raw_filters or {}).get("policy_type"), str):
            heuristic_policy = self._heuristic_policy_type((raw_filters or {}).get("policy_type"))
            if heuristic_policy:
                cleaned["policy_type"] = heuristic_policy

        if "country" not in cleaned and isinstance((raw_filters or {}).get("country"), str):
            cleaned["country"] = self._normalize_metadata_token((raw_filters or {}).get("country"))

        return cleaned

    def _prefer_latest_chunks(self, candidates: List[VectorStoreResult]) -> List[VectorStoreResult]:
        if not candidates:
            return candidates

        latest_by_family: Dict[str, bool] = {}
        for item in candidates:
            family = str(item.metadata.get("document_key") or "")
            if not family:
                continue
            latest_by_family[family] = latest_by_family.get(family, False) or bool(item.metadata.get("is_latest"))

        filtered = [
            item
            for item in candidates
            if not str(item.metadata.get("document_key") or "")
            or not latest_by_family.get(str(item.metadata.get("document_key") or ""), False)
            or bool(item.metadata.get("is_latest"))
        ]

        filtered.sort(
            key=lambda item: (
                1 if bool(item.metadata.get("is_latest")) else 0,
                str(item.metadata.get("effective_date") or ""),
                str(item.metadata.get("version") or ""),
                self._result_relevance_score(item),
            ),
            reverse=True,
        )
        return filtered

    def _normalize_filter_value(self, key: str, value: str) -> Optional[str]:
        if key == "version":
            lowered = value.strip().lower()
            return "latest" if lowered == "latest" else None

        if key not in self._metadata_dimensions:
            return value.strip()

        normalized_search = self._normalize_search_value(value)
        aliases = self._metadata_dimensions.get(key, {})

        if normalized_search in aliases:
            return aliases[normalized_search]

        for alias, canonical in sorted(aliases.items(), key=lambda item: len(item[0]), reverse=True):
            if alias and alias in normalized_search:
                return canonical

        tokenized = self._normalize_metadata_token(value)
        if tokenized in set(aliases.values()):
            return tokenized

        return None

    def _normalize_search_value(self, value: str) -> str:
        return re.sub(r"\s+", " ", (value or "").strip().lower())

    def _normalize_metadata_token(self, value: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", (value or "").strip().lower())
        return cleaned.strip("_")

    def _heuristic_policy_type(self, value: str) -> Optional[str]:
        normalized = self._normalize_search_value(value)
        if "relocation" in normalized:
            return "relocation"
        if "leave" in normalized:
            return "leave"
        if "meal" in normalized or "pluxee" in normalized:
            return "meal_card"
        if "travel" in normalized:
            return "travel"
        return None

    def _prefer_query_anchored_chunks(
        self,
        candidates: List[VectorStoreResult],
        anchors: Optional[List[str]] = None,
    ) -> List[VectorStoreResult]:
        if not anchors:
            return candidates

        scored: List[tuple[int, float, VectorStoreResult]] = []
        max_anchor_score = 0
        for item in candidates:
            anchor_score = self._anchor_score(item, anchors)
            max_anchor_score = max(max_anchor_score, anchor_score)
            scored.append((anchor_score, self._result_relevance_score(item), item))

        if max_anchor_score <= 0:
            return candidates

        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [item for _, _, item in scored]

    def _anchor_score(self, item: VectorStoreResult, anchors: List[str]) -> int:
        haystack = " ".join(
            [
                str(item.text or item.metadata.get("text") or "").lower(),
                str(item.metadata.get("file_name") or "").lower(),
                str(item.metadata.get("section_title") or "").lower(),
            ]
        )
        score = 0
        for anchor in anchors:
            if anchor and anchor in haystack:
                score += max(1, min(4, len(anchor.split())))
        return score

    def _dedupe_citations(self, citations: List[Citation]) -> List[Citation]:
        deduped: "OrderedDict[str, Citation]" = OrderedDict()
        for citation in citations:
            key = "|".join(
                [
                    str(citation.source_type or ""),
                    str(citation.document_name or ""),
                    str(citation.page_number or ""),
                    str(citation.section or ""),
                    str(citation.api_name or ""),
                    str(citation.model_name or ""),
                ]
            )
            existing = deduped.get(key)
            if existing is None:
                deduped[key] = citation
                continue
            existing_conf = float(existing.confidence or 0.0)
            candidate_conf = float(citation.confidence or 0.0)
            if candidate_conf > existing_conf:
                deduped[key] = citation
        return list(deduped.values())

    def _build_citations(self, results: List[VectorStoreResult]) -> List[Citation]:
        return self._dedupe_citations([self._citation_from_chunk(item) for item in results])

    def _contains_structured_content(self, retrieved: List[VectorStoreResult]) -> bool:
        structured_types = {
            item.strip().lower()
            for item in str(self._settings.rag_structured_content_types or "").split(",")
            if item.strip()
        }
        if not structured_types:
            structured_types = set()
        for item in retrieved[: self._settings.rag_max_context_docs]:
            content_type = str(item.metadata.get("content_type") or "").strip().lower()
            block_type = str(item.metadata.get("content_block_type") or item.metadata.get("block_type") or "").strip().lower()
            if (
                content_type in structured_types
                or block_type in {"table", "xlsx_row", "xlsx_table", "csv_row", "csv_table", "ppt_slide", "ppt_notes"}
                or bool(item.metadata.get("table_context_preserved"))
            ):
                return True
        return False
