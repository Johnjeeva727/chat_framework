from __future__ import annotations

import logging
from functools import lru_cache

from app.answer_formatter.service import AnswerFormatterService
from app.core.settings import get_settings
from app.domain.memory.conversation_context_service import ConversationContextService
from app.domain.memory.session_repository import SessionRepository
from app.domain.memory.session_store import SessionStore
from app.domain.rag.chunking_strategy import ChunkingStrategy
from app.domain.rag.hybrid_fusion import HybridFusion
from app.domain.rag.keyword_retriever import KeywordRetriever
from app.domain.rag.prompt_builder import PromptBuilder
from app.domain.rag.query_filter_builder import QueryFilterBuilder
from app.domain.rag.query_rewriter import QueryRewriter
from app.domain.rag.retriever import Retriever
from app.domain.services.chat_service import ChatService
from app.domain.services.document_version_resolver import DocumentVersionResolver
from app.domain.services.ingestion_service import IngestionService
from app.domain.services.index_registry import IndexRegistry
from app.domain.services.auth_service import AuthService
from app.domain.services.archive_cleanup_service import ArchiveCleanupService
from app.domain.services.auto_index_service import AutoIndexService
from app.domain.services.context_compressor import ContextCompressor
from app.domain.services.rag_service import RagService
from app.domain.services.reranker import Reranker
from app.domain.tools.init import register_tools
from app.infrastructure.auth.auth_factory import get_auth_provider
from app.infrastructure.cache.cache_factory import get_cache_manager
from app.infrastructure.cache.redis_client import RedisClient
from app.infrastructure.cache.redis_client_impl import AsyncRedisClient
from app.infrastructure.metadata.metadata_extractor import MetadataExtractor
from app.infrastructure.cache.request_cache_service import RequestCacheService
from app.infrastructure.cache.rate_limit_service import RateLimitService
from app.metrics.factory import get_metrics_provider
from app.metrics.cache_metrics import CacheMetricsService
from app.observability.audit_logs import AuditLogger
from app.infrastructure.parsers.parser_factory import ParserFactory
from app.infrastructure.secrets.secrets_factory import get_secrets_provider
from app.infrastructure.session.in_memory_session_store import InMemorySessionStore
from app.infrastructure.session.redis_session_store import RedisSessionStore
from app.infrastructure.storage.storage_factory import get_storage_provider
from app.infrastructure.vector_store.hybrid_retriever import HybridRetriever
from app.semantic_cache.factory import get_semantic_cache_service
from app.domain.rag.citation_builder import CitationBuilder
from app.domain.rag.evidence_evaluator import EvidenceEvaluator

logger = logging.getLogger(__name__)

# ==============================
# SETTINGS
# ==============================
@lru_cache
def provide_settings():
    return get_settings()


# ==============================
# CORE INFRASTRUCTURE
# ==============================
@lru_cache
def provide_llm():
    from app.infrastructure.llm.model_factory import get_llm

    return get_llm()


@lru_cache
def provide_embeddings():
    from app.infrastructure.embeddings.embedding_factory import get_embeddings

    return get_embeddings()


@lru_cache
def provide_vector_store():
    from app.infrastructure.vector_store.vector_store_factory import get_vector_store

    return get_vector_store()


@lru_cache
def provide_storage_provider():
    return get_storage_provider()


@lru_cache
def provide_auth_provider():
    return get_auth_provider()


@lru_cache
def provide_secrets_provider():
    return get_secrets_provider()


@lru_cache
def provide_cache_manager():
    return get_cache_manager()


@lru_cache
def provide_metrics_provider():
    return get_metrics_provider()


@lru_cache
def provide_cache_metrics_service() -> CacheMetricsService:
    return CacheMetricsService(provide_metrics_provider())


@lru_cache
def provide_redis_client() -> RedisClient | None:
    settings = provide_settings()

    wants_redis_for_sessions = (
        (settings.session_store_backend or "memory").lower() == "redis"
    )
    redis_enabled = bool(getattr(settings, "redis_enabled", False))

    if not redis_enabled and not wants_redis_for_sessions:
        return None

    return AsyncRedisClient()


# ==============================
# TOOL REGISTRATION
# ==============================
@lru_cache
def initialize_tools():
    register_tools()
    return True


# ==============================
# PARSING / CHUNKING / VERSIONING
# ==============================
@lru_cache
def provide_parser_factory():
    return ParserFactory()


@lru_cache
def provide_metadata_extractor():
    return MetadataExtractor()


@lru_cache
def provide_chunking_strategy():
    settings = provide_settings()
    return ChunkingStrategy(
        max_chars=settings.chunking_max_chars,
        overlap_chars=settings.chunking_overlap_chars,
        min_chunk_chars=settings.chunking_min_chunk_chars,
    )


@lru_cache
def provide_query_filter_builder():
    return QueryFilterBuilder(llm=provide_llm())


@lru_cache
def provide_index_registry() -> IndexRegistry:
    return IndexRegistry(redis_client=provide_redis_client(), redis_ttl_seconds=None)


@lru_cache
def provide_document_version_resolver():
    return DocumentVersionResolver()


@lru_cache
def provide_auto_index_service() -> AutoIndexService:
    settings = provide_settings()

    return AutoIndexService(
        ingestion_service=provide_ingestion_service(),
        interval_seconds=settings.auto_index_interval_seconds,
        enabled=settings.auto_index_enabled,
    )


# ==============================
# STEP 7 COMPONENTS
# ==============================
@lru_cache
def provide_query_rewriter() -> QueryRewriter:
    settings = provide_settings()

    logger.info(
        "query_rewriter_initialized",
        extra={
            "component": "DI",
            "enabled": settings.rag_enable_query_rewrite,
            "rewrite_count": settings.rag_query_rewrite_count,
        },
    )

    return QueryRewriter(
        llm=provide_llm(),
        enabled=settings.rag_enable_query_rewrite,
        max_rewrites=settings.rag_query_rewrite_count,
    )


@lru_cache
def provide_keyword_retriever() -> KeywordRetriever:
    settings = provide_settings()

    logger.info(
        "keyword_retriever_initialized",
        extra={
            "component": "DI",
            "fetch_limit": settings.rag_keyword_fetch_limit,
        },
    )

    return KeywordRetriever(
        store=provide_vector_store(),
        fetch_limit=settings.rag_keyword_fetch_limit,
    )


@lru_cache
def provide_hybrid_fusion() -> HybridFusion:
    settings = provide_settings()

    logger.info(
        "hybrid_fusion_initialized",
        extra={
            "component": "DI",
            "rrf_k": settings.rag_rrf_k,
            "dense_weight": settings.hybrid_retrieval_dense_weight,
            "keyword_weight": settings.hybrid_retrieval_keyword_weight,
        },
    )

    return HybridFusion(
        rrf_k=settings.rag_rrf_k,
        dense_weight=settings.hybrid_retrieval_dense_weight,
        keyword_weight=settings.hybrid_retrieval_keyword_weight,
    )


@lru_cache
def provide_reranker() -> Reranker:
    logger.info("reranker_initialized", extra={"component": "DI"})
    return Reranker(llm=provide_llm())


@lru_cache
def provide_retriever() -> Retriever:
    settings = provide_settings()

    logger.info(
        "retriever_initialized",
        extra={
            "component": "DI",
            "query_rewrite_enabled": settings.rag_enable_query_rewrite,
            "rewrite_count": settings.rag_query_rewrite_count,
            "hybrid_enabled": settings.rag_hybrid_enabled,
        },
    )

    return Retriever(
        embeddings=provide_embeddings(),
        store=provide_vector_store(),
        filter_builder=provide_query_filter_builder(),
        query_rewriter=provide_query_rewriter(),
        keyword_retriever=provide_keyword_retriever(),
        hybrid_fusion=provide_hybrid_fusion(),
        llm=provide_llm(),
        enable_query_rewrite=settings.rag_enable_query_rewrite,
        max_rewritten_queries=settings.rag_query_rewrite_count,
    )


@lru_cache
def provide_evidence_evaluator() -> EvidenceEvaluator:
    settings = provide_settings()
    return EvidenceEvaluator(
        min_docs=settings.rag_min_evidence_docs,
        min_average_score=settings.rag_min_average_score,
        min_max_score=settings.rag_min_max_score,
    )


@lru_cache
def provide_context_compressor() -> ContextCompressor:
    return ContextCompressor(llm=provide_llm())


@lru_cache
def provide_citation_builder() -> CitationBuilder:
    return CitationBuilder()


# ==============================
# SESSION / MEMORY
# ==============================
@lru_cache
def provide_session_store() -> SessionStore:
    settings = provide_settings()
    backend = (settings.session_store_backend or "memory").lower()

    if backend == "redis":
        redis_client = provide_redis_client()
        if redis_client is None:
            raise RuntimeError(
                "SESSION_STORE_BACKEND is 'redis' but Redis client is not available. "
                "Enable REDIS_ENABLED=true and configure Redis settings."
            )
        return RedisSessionStore(redis_client)

    return InMemorySessionStore()


@lru_cache
def provide_session_repository() -> SessionRepository:
    settings = provide_settings()
    return SessionRepository(
        store=provide_session_store(),
        ttl_seconds=settings.session_ttl_seconds,
    )


@lru_cache
def provide_conversation_context_service() -> ConversationContextService:
    return ConversationContextService(
        provide_session_repository(),
        llm=provide_llm(),
        embeddings=provide_embeddings(),
    )


@lru_cache
def provide_request_cache_service() -> RequestCacheService:
    return RequestCacheService(provide_cache_manager())


@lru_cache
def provide_semantic_cache_service():
    return get_semantic_cache_service(provide_embeddings())


@lru_cache
def provide_answer_formatter_service() -> AnswerFormatterService:
    return AnswerFormatterService(provide_llm())


@lru_cache
def provide_rate_limit_service() -> RateLimitService:
    return RateLimitService(provide_cache_manager())


@lru_cache
def provide_audit_logger() -> AuditLogger:
    return AuditLogger()


# ==============================
# INGESTION SERVICE
# ==============================
@lru_cache
def provide_ingestion_service() -> IngestionService:
    return IngestionService(
        embeddings=provide_embeddings(),
        store=provide_vector_store(),
        blob_storage=provide_storage_provider(),
        parser_factory=provide_parser_factory(),
        chunking_strategy=provide_chunking_strategy(),
        index_registry=provide_index_registry(),
        version_resolver=provide_document_version_resolver(),
        metadata_extractor=provide_metadata_extractor(),
    )


# ==============================
# RAG SERVICE
# ==============================
@lru_cache
def provide_rag_service() -> RagService:
    logger.info(
        "rag_service_initialized",
        extra={"component": "DI", "evidence_evaluation": True, "citations": True},
    )

    return RagService(
        embeddings=provide_embeddings(),
        vector_store=provide_vector_store(),
        llm=provide_llm(),
        cache_manager=provide_cache_manager(),
        reranker=provide_reranker(),
        compressor=provide_context_compressor(),
        hybrid_retriever=HybridRetriever(provide_vector_store()),
        storage_provider=provide_storage_provider(),
        parser_factory=provide_parser_factory(),
    )


# ==============================
# CHAT SERVICE
# ==============================
@lru_cache
def provide_chat_service() -> ChatService:
    initialize_tools()

    return ChatService(
        llm=provide_llm(),
        rag_service=provide_rag_service(),
        context_service=provide_conversation_context_service(),
        redis_client=provide_redis_client(),
        request_cache_service=provide_request_cache_service(),
        semantic_cache_service=provide_semantic_cache_service(),
        metrics_provider=provide_metrics_provider(),
        answer_formatter_service=provide_answer_formatter_service(),
        cache_metrics_service=provide_cache_metrics_service(),
    )


# ==============================
# TOKEN PROVIDER FACTORY - AUTH
# ==============================
@lru_cache(maxsize=1)
def provide_token_provider():
    settings = get_settings()
    provider_name = getattr(settings, "auth_provider", "local")

    if provider_name == "azure_ad":
        raise NotImplementedError(
            "AzureADProvider not yet implemented. "
            "Set AUTH_PROVIDER=local or implement azure_ad_provider.py for P11."
        )

    from app.infrastructure.auth.local_jwt_provider import LocalJWTProvider

    return LocalJWTProvider(
        secret_key=settings.jwt_secret_key,
        expire_hours=settings.jwt_expire_hours,
        algorithm=settings.jwt_algorithm,
    )


@lru_cache(maxsize=1)
def provide_auth_service():
    s = get_settings()
    redis = provide_redis_client()

    return AuthService(
        token_provider=provide_token_provider(),
        redis_client=redis,
        session_ttl_seconds=s.session_ttl_seconds,
        user_memory_ttl_seconds=s.user_memory_ttl_seconds,
    )


@lru_cache(maxsize=1)
def provide_archive_cleanup_service() -> ArchiveCleanupService:
    return ArchiveCleanupService()
