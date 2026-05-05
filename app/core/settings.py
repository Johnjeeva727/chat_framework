from __future__ import annotations

import json
import os
from functools import lru_cache
from typing import Any, Dict, List

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.config_loader import load_yaml_configs


class Settings(BaseSettings):
    # =========================================================
    # ENVIRONMENT
    # =========================================================
    app_env: str = Field(default="local", alias="APP_ENV")
    enable_observability: bool = Field(default=True, alias="ENABLE_OBSERVABILITY")
    enable_metrics: bool = Field(default=False, alias="ENABLE_METRICS")
    metrics_enabled: bool = Field(default=False, alias="METRICS_ENABLED")
    enable_tracing: bool = Field(default=False, alias="ENABLE_TRACING")
    metrics_provider: str | None = Field(default=None, alias="METRICS_PROVIDER")
    metrics_auth_token: str | None = Field(default=None, alias="METRICS_AUTH_TOKEN")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: str = Field(default="json", alias="LOG_FORMAT")
    service_name: str = Field(default="enterprise-chatbot", alias="SERVICE_NAME")
    environment: str = Field(default="development", alias="ENVIRONMENT")

    # =========================================================
    # AZURE OPENAI
    # =========================================================
    azure_openai_endpoint: str | None = Field(default=None, alias="AZURE_OPENAI_ENDPOINT")
    azure_openai_api_key: str | None = Field(default=None, alias="AZURE_OPENAI_API_KEY")
    azure_openai_deployment: str | None = Field(default=None, alias="AZURE_OPENAI_DEPLOYMENT")
    azure_openai_api_version: str = Field(default="2024-12-01-preview", alias="AZURE_OPENAI_API_VERSION")
    azure_embeddings_deployment: str | None = Field(default=None, alias="AZURE_EMBEDDINGS_DEPLOYMENT")

    # =========================================================
    # AZURE BLOB STORAGE
    # =========================================================
    azure_blob_connection_string: str | None = Field(default=None, alias="AZURE_BLOB_CONNECTION_STRING")
    azure_blob_container: str | None = Field(default=None, alias="AZURE_BLOB_CONTAINER")

    # =========================================================
    # OPENAI (OPTIONAL)
    # =========================================================
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")
    token_count_model_name: str | None = Field(default=None, alias="TOKEN_COUNT_MODEL_NAME")
    llm_max_input_tokens: int = Field(default=8192, alias="LLM_MAX_INPUT_TOKENS")
    llm_default_temperature: float = Field(default=0.1, alias="LLM_DEFAULT_TEMPERATURE")
    llm_reserved_output_tokens: int = Field(
        default=1024,
        alias="LLM_RESERVED_OUTPUT_TOKENS",
    )

    # =========================================================
    # AZURE INFRA
    # =========================================================
    azure_storage_account_key: str | None = Field(default=None, alias="AZURE_STORAGE_ACCOUNT_KEY")
    azure_key_vault_url: str | None = Field(default=None, alias="AZURE_KEYVAULT_URL")

    # =========================================================
    # AZURE IDENTITY
    # =========================================================
    azure_tenant_id: str | None = Field(default=None, alias="AZURE_TENANT_ID")
    azure_client_id: str | None = Field(default=None, alias="AZURE_CLIENT_ID")
    azure_client_secret: str | None = Field(default=None, alias="AZURE_CLIENT_SECRET")

    # =========================================================
    # AWS
    # =========================================================
    aws_access_key_id: str | None = Field(default=None, alias="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str | None = Field(default=None, alias="AWS_SECRET_ACCESS_KEY")

    # =========================================================
    # POSTGRESQL
    # =========================================================
    postgres_dsn: str | None = Field(default=None, alias="POSTGRES_DSN")
    postgres_user: str = Field(default="chatbotuser", alias="POSTGRES_USER")
    postgres_password: str | None = Field(default=None, alias="POSTGRES_PASSWORD")
    postgres_db: str = Field(default="chatbotdb", alias="POSTGRES_DB")

    # =========================================================
    # AUTH / JWT
    # =========================================================
    auth_provider: str = Field(default="local", alias="AUTH_PROVIDER")
    jwt_secret_key: str | None = Field(default=None, alias="JWT_SECRET_KEY")
    jwt_algorithm: str = Field(default="HS256", alias="JWT_ALGORITHM")
    jwt_expire_hours: int = Field(default=24, alias="JWT_EXPIRE_HOURS")

    # =========================================================
    # REDIS / CACHE
    # =========================================================
    redis_enabled: bool = Field(default=True, alias="REDIS_ENABLED")
    redis_host: str = Field(default="redis-cache", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")
    redis_password: str | None = Field(default=None, alias="REDIS_PASSWORD")
    redis_db: int = Field(default=0, alias="REDIS_DB")
    redis_ssl: bool = Field(default=False, alias="REDIS_SSL")

    cache_enabled: bool = Field(default=True, alias="CACHE_ENABLED")
    cache_ttl_seconds: int = Field(default=3600, alias="CACHE_TTL_SECONDS")

    cache_default_ttl_seconds: int = Field(default=900, alias="CACHE_DEFAULT_TTL_SECONDS")
    cache_rag_ttl_seconds: int = Field(default=900, alias="CACHE_RAG_TTL_SECONDS")
    cache_embedding_ttl_seconds: int = Field(default=86400, alias="CACHE_EMBEDDING_TTL_SECONDS")
    cache_tool_ttl_seconds: int = Field(default=300, alias="CACHE_TOOL_TTL_SECONDS")
    cache_auth_ttl_seconds: int = Field(default=3600, alias="CACHE_AUTH_TTL_SECONDS")
    cache_ttl_by_class: Dict[str, int] = Field(default_factory=dict, alias="CACHE_TTL_BY_CLASS")
    semantic_cache_enabled: bool = Field(default=True, alias="SEMANTIC_CACHE_ENABLED")
    semantic_cache_provider: str | None = Field(default=None, alias="SEMANTIC_CACHE_PROVIDER")
    semantic_cache_scope_prefix: str | None = Field(default=None, alias="SEMANTIC_CACHE_SCOPE_PREFIX")
    semantic_cache_ttl_seconds: int = Field(default=1800, alias="SEMANTIC_CACHE_TTL_SECONDS")
    semantic_cache_similarity_threshold: float = Field(
        default=0.72,
        alias="SEMANTIC_CACHE_SIMILARITY_THRESHOLD",
    )
    semantic_cache_validation_threshold: float = Field(
        default=0.8,
        alias="SEMANTIC_CACHE_VALIDATION_THRESHOLD",
    )
    semantic_cache_candidate_limit: int = Field(
        default=5,
        alias="SEMANTIC_CACHE_CANDIDATE_LIMIT",
    )
    semantic_cache_embedding_precision: int = Field(
        default=6,
        alias="SEMANTIC_CACHE_EMBEDDING_PRECISION",
    )
    semantic_cache_context_bonus: float = Field(
        default=0.05,
        alias="SEMANTIC_CACHE_CONTEXT_BONUS",
    )
    semantic_cache_reranking_enabled: bool = Field(
        default=True,
        alias="SEMANTIC_CACHE_RERANKING_ENABLED",
    )
    semantic_cache_min_store_confidence: float = Field(
        default=0.7,
        alias="SEMANTIC_CACHE_MIN_STORE_CONFIDENCE",
    )
    semantic_cache_index_provider: str | None = Field(
        default=None,
        alias="SEMANTIC_CACHE_INDEX_PROVIDER",
    )
    semantic_cache_index_hnsw_m: int = Field(
        default=32,
        alias="SEMANTIC_CACHE_INDEX_HNSW_M",
    )
    semantic_cache_index_ef_search: int = Field(
        default=64,
        alias="SEMANTIC_CACHE_INDEX_EF_SEARCH",
    )
    semantic_cache_index_refresh_interval_seconds: int = Field(
        default=15,
        alias="SEMANTIC_CACHE_INDEX_REFRESH_INTERVAL_SECONDS",
    )
    semantic_cache_require_org_id: bool = Field(
        default=True,
        alias="SEMANTIC_CACHE_REQUIRE_ORG_ID",
    )
    semantic_cache_warmup_scopes: List[str] = Field(
        default_factory=list,
        alias="SEMANTIC_CACHE_WARMUP_SCOPES",
    )
    semantic_cache_shortlist_limit: int = Field(
        default=24,
        alias="SEMANTIC_CACHE_SHORTLIST_LIMIT",
    )
    answer_view_enabled: bool = Field(default=True, alias="ANSWER_VIEW_ENABLED")
    answer_view_default: str | None = Field(default=None, alias="ANSWER_VIEW_DEFAULT")
    answer_view_apply_on_cache_hit: bool = Field(
        default=True,
        alias="ANSWER_VIEW_APPLY_ON_CACHE_HIT",
    )
    answer_view_preserve_tables: bool = Field(
        default=True,
        alias="ANSWER_VIEW_PRESERVE_TABLES",
    )
    answer_view_concise_instruction: str | None = Field(
        default=None,
        alias="ANSWER_VIEW_CONCISE_INSTRUCTION",
    )
    answer_view_detailed_instruction: str | None = Field(
        default=None,
        alias="ANSWER_VIEW_DETAILED_INSTRUCTION",
    )

    # =========================================================
    # SESSION / MEMORY
    # =========================================================
    session_store_backend: str = Field(default="redis", alias="SESSION_STORE_BACKEND")
    session_ttl_seconds: int = Field(default=86400, alias="SESSION_TTL_SECONDS")
    session_history_turn_limit: int = Field(default=25, alias="SESSION_HISTORY_TURN_LIMIT")
    session_summary_trigger_turns: int = Field(default=10, alias="SESSION_SUMMARY_TRIGGER_TURNS")
    session_summary_history_turns: int = Field(default=12, alias="SESSION_SUMMARY_HISTORY_TURNS")
    session_memory_ttl_seconds: int = Field(default=86400, alias="SESSION_MEMORY_TTL_SECONDS")
    user_memory_ttl_seconds: int = Field(default=7776000, alias="USER_MEMORY_TTL_SECONDS")
    context_window_token_budget: int = Field(
        default=1800,
        alias="CONTEXT_WINDOW_TOKEN_BUDGET",
    )
    context_window_recent_turns: int = Field(
        default=4,
        alias="CONTEXT_WINDOW_RECENT_TURNS",
    )
    context_related_sessions_limit: int = Field(
        default=3,
        alias="CONTEXT_RELATED_SESSIONS_LIMIT",
    )
    follow_up_similarity_threshold: float = Field(
        default=0.82,
        alias="FOLLOW_UP_SIMILARITY_THRESHOLD",
    )
    follow_up_strong_similarity_threshold: float = Field(
        default=0.9,
        alias="FOLLOW_UP_STRONG_SIMILARITY_THRESHOLD",
    )
    follow_up_short_query_token_limit: int = Field(
        default=8,
        alias="FOLLOW_UP_SHORT_QUERY_TOKEN_LIMIT",
    )
    follow_up_reference_terms: str = Field(
        default="it,this,that,those,these,they,them,there,one,ones,same,previous,earlier,above,also",
        alias="FOLLOW_UP_REFERENCE_TERMS",
    )
    follow_up_include_summary: bool = Field(
        default=True,
        alias="FOLLOW_UP_INCLUDE_SUMMARY",
    )

    memory_guardrail_max_value_length: int = Field(default=300, alias="MEMORY_GUARDRAIL_MAX_VALUE_LENGTH")

    rate_limit_enabled: bool = Field(default=True, alias="RATE_LIMIT_ENABLED")
    rate_limit_window_seconds: int = Field(default=60, alias="RATE_LIMIT_WINDOW_SECONDS")
    rate_limit_user_requests: int = Field(default=30, alias="RATE_LIMIT_USER_REQUESTS")
    rate_limit_org_requests: int = Field(default=120, alias="RATE_LIMIT_ORG_REQUESTS")

    archive_cleanup_enabled: bool = Field(default=True, alias="ARCHIVE_CLEANUP_ENABLED")
    archive_cleanup_run_on_startup: bool = Field(default=True, alias="ARCHIVE_CLEANUP_RUN_ON_STARTUP")

    # =========================================================
    # RAG INGESTION
    # =========================================================
    enable_startup_ingestion: bool = Field(default=False, alias="ENABLE_STARTUP_INGESTION")
    chunk_size: int = Field(default=1200, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, alias="CHUNK_OVERLAP")
    chunking_max_chars: int = Field(default=1400, alias="CHUNKING_MAX_CHARS")
    chunking_overlap_chars: int = Field(default=250, alias="CHUNKING_OVERLAP_CHARS")
    chunking_min_chunk_chars: int = Field(default=350, alias="CHUNKING_MIN_CHUNK_CHARS")
    blob_list_sort_key: str = Field(default="source", alias="BLOB_LIST_SORT_KEY")
    rag_cache_ttl_seconds: int = Field(default=3600, alias="RAG_CACHE_TTL_SECONDS")
    min_relevance_threshold: float = Field(default=0.5, alias="MIN_RELEVANCE_THRESHOLD")
    reranker_type: str = Field(default="llm", alias="RERANKER_TYPE")
    rag_structured_relevance_factor: float = Field(default=0.75, alias="RAG_STRUCTURED_RELEVANCE_FACTOR")
    rag_structured_content_types: str = Field(
        default="csv,doc,docx,ods,ppt,pptx,tsv,xls,xlsx",
        alias="RAG_STRUCTURED_CONTENT_TYPES",
    )
    allow_low_confidence_rag_answer: bool = Field(default=True, alias="ALLOW_LOW_CONFIDENCE_RAG_ANSWER")
    rag_default_compression_tokens: int = Field(
        default=2400,
        alias="RAG_DEFAULT_COMPRESSION_TOKENS",
    )
    rag_structured_compression_tokens: int = Field(
        default=3200,
        alias="RAG_STRUCTURED_COMPRESSION_TOKENS",
    )
    rag_grounding_threshold: float = Field(
        default=0.4,
        alias="RAG_GROUNDING_THRESHOLD",
    )
    rag_structured_grounding_threshold: float = Field(
        default=0.28,
        alias="RAG_STRUCTURED_GROUNDING_THRESHOLD",
    )
    rag_overlap_grounding_floor: float = Field(
        default=0.45,
        alias="RAG_OVERLAP_GROUNDING_FLOOR",
    )
    rag_no_answer_message: str = Field(
        default="I could not find a reliable answer in the available knowledge base for your query. Please contact HR/IT for assistance.",
        alias="RAG_NO_ANSWER_MESSAGE",
    )
    rag_log_preview_limit: int = Field(default=5, alias="RAG_LOG_PREVIEW_LIMIT")
    rag_min_retrieval_k: int = Field(default=12, alias="RAG_MIN_RETRIEVAL_K")
    rag_retrieval_multiplier: int = Field(default=4, alias="RAG_RETRIEVAL_MULTIPLIER")
    table_retrieval_boost: bool = Field(default=True, alias="TABLE_RETRIEVAL_BOOST")
    hybrid_retrieval_keyword_weight: float = Field(
        default=0.3,
        alias="HYBRID_RETRIEVAL_KEYWORD_WEIGHT",
    )
    hybrid_retrieval_dense_weight: float = Field(
        default=0.7,
        alias="HYBRID_RETRIEVAL_DENSE_WEIGHT",
    )
    source_hydration_enabled: bool = Field(default=True, alias="SOURCE_HYDRATION_ENABLED")
    source_hydration_cache_size: int = Field(default=32, alias="SOURCE_HYDRATION_CACHE_SIZE")
    citation_snippet_length: int = Field(default=200, alias="CITATION_SNIPPET_LENGTH")
    citation_metadata_allowed_fields: str = Field(
        default="file_name,section_title,page_number,sheet_name,row_start,row_end,table_name,folder,url,document_key,content_type",
        alias="CITATION_METADATA_ALLOWED_FIELDS",
    )

    # =========================================================
    # TOKEN TRACKING / AUDIT
    # =========================================================
    token_tracking_enabled: bool = Field(default=True, alias="TOKEN_TRACKING_ENABLED")
    token_tracking_encoding_name: str = Field(
        default="cl100k_base",
        alias="TOKEN_TRACKING_ENCODING_NAME",
    )
    audit_logging_enabled: bool = Field(default=True, alias="AUDIT_LOGGING_ENABLED")
    audit_log_path: str = Field(
        default="audit_logs/chat_audit.jsonl",
        alias="AUDIT_LOG_PATH",
    )
    audit_log_compression: str = Field(
        default="gzip",
        alias="AUDIT_LOG_COMPRESSION",
    )

    # =========================================================
    # STEP 4 - METADATA RULES
    # =========================================================
    metadata_rules_path: str = Field(
        default="configs/metadata_rules.yaml",
        alias="METADATA_RULES_PATH",
    )

    # =========================================================
    # STEP 7 - HYBRID RETRIEVAL
    # =========================================================
    rag_enable_query_rewrite: bool = True
    rag_query_rewrite_count: int = 3
    rag_hybrid_enabled: bool = True
    rag_rrf_k: int = 60
    rag_keyword_fetch_limit: int = 300

    # =========================================================
    # STEP 8 - ANSWER GROUNDING
    # =========================================================
    rag_min_evidence_docs: int = Field(default=1)
    rag_min_average_score: float = Field(default=0.20)
    rag_min_max_score: float = Field(default=0.30)
    rag_max_context_docs: int = Field(default=6)
    rag_max_chars_per_doc: int = Field(default=6000)

    # =========================================================
    # STEP 9 - AUTO INDEXING
    # =========================================================
    auto_index_enabled: bool = Field(default=True, alias="AUTO_INDEX_ENABLED")
    auto_index_interval_seconds: int = Field(default=300, alias="AUTO_INDEX_INTERVAL_SECONDS")
    auto_index_run_on_startup: bool = Field(default=True, alias="AUTO_INDEX_RUN_ON_STARTUP")
    ingestion_concurrency: int = Field(default=4, alias="INGESTION_CONCURRENCY")
    ingestion_log_interval: int = Field(default=10, alias="INGESTION_LOG_INTERVAL")
    ingestion_timeout_seconds: int = Field(default=3600, alias="INGESTION_TIMEOUT_SECONDS")
    health_check_timeout_seconds: int = Field(default=5, alias="HEALTH_CHECK_TIMEOUT_SECONDS")

    # =========================================================
    # EXTERNAL APIs (POSTMAN / PROD)
    # =========================================================
    external_api_1_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EXTERNAL_API_1_BASE_URL", "PEOPLESTRONG_BASE_URL"),
    )
    external_api_1_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EXTERNAL_API_1_API_KEY", "PEOPLESTRONG_API_KEY"),
    )
    external_api_1_auth_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EXTERNAL_API_1_AUTH_TOKEN", "PEOPLESTRONG_AUTH_TOKEN"),
    )

    external_api_2_base_url: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EXTERNAL_API_2_BASE_URL", "REMEDY_BASE_URL"),
    )
    external_api_2_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EXTERNAL_API_2_API_KEY", "REMEDY_API_KEY"),
    )
    external_api_2_auth_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices("EXTERNAL_API_2_AUTH_TOKEN", "REMEDY_AUTH_TOKEN"),
    )
    secrets_backend: str = Field(default="env", alias="SECRETS_BACKEND")

    # =========================================================
    # YAML CONFIG
    # =========================================================
    config: Dict[str, Any] = {}

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        populate_by_name=True,
        extra="ignore",
    )

    @field_validator("cache_ttl_by_class", mode="before")
    @classmethod
    def _parse_cache_ttl_by_class(cls, value: Any) -> Dict[str, int]:
        if value is None or value == "":
            return {}
        if isinstance(value, dict):
            return {str(key): int(item) for key, item in value.items()}
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return {}
            if isinstance(parsed, dict):
                return {str(key): int(item) for key, item in parsed.items()}
        return {}

    @field_validator("semantic_cache_warmup_scopes", mode="before")
    @classmethod
    def _parse_semantic_cache_warmup_scopes(cls, value: Any) -> List[str]:
        if value is None or value == "":
            return []
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = [item.strip() for item in value.split(",") if item.strip()]
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        return []


# =========================================================
# CONFIG MERGE
# =========================================================
def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


# =========================================================
# SETTINGS FACTORY
# =========================================================
# Maps APP_ENV values → actual yaml filenames under configs/
# Allows APP_ENV=production, APP_ENV=prod, APP_ENV=local, APP_ENV=development, etc.
_ENV_YAML_MAP: dict[str, str] = {
    "production": "prod",
    "prod":       "prod",
    "local":      "local",
    "development":"local",
    "dev":        "local",
}


@lru_cache
def get_settings() -> Settings:
    s = Settings()

    base_cfg = load_yaml_configs("configs/base.yaml")

    # Resolve the yaml filename for the current APP_ENV
    yaml_name = _ENV_YAML_MAP.get(s.app_env.lower(), s.app_env)
    env_cfg_path = f"configs/{yaml_name}.yaml"
    env_cfg = load_yaml_configs(env_cfg_path)

    import logging
    logging.getLogger(__name__).info(
        "config_loaded",
        extra={
            "app_env": s.app_env,
            "yaml_file": env_cfg_path,
            "vector_store_provider": env_cfg.get("vector_store", {}).get("provider", "NOT SET in env yaml"),
        },
    )

    s.config = _deep_merge(base_cfg, env_cfg)
    logging_cfg = s.config.get("logging", {}) if isinstance(s.config, dict) else {}
    if "LOG_LEVEL" not in os.environ and isinstance(logging_cfg, dict):
        cfg_level = logging_cfg.get("level")
        if cfg_level:
            s.log_level = str(cfg_level)
        cfg_format = logging_cfg.get("format")
        if cfg_format:
            s.log_format = str(cfg_format)
    return s


def clear_settings_cache() -> None:
    get_settings.cache_clear()
