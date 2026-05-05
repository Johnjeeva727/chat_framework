from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Iterable

from dotenv import load_dotenv
from fastapi import FastAPI

from app.core.logging import setup_logging
from app.core.settings import clear_settings_cache, get_settings
from app.core.dependency_injection import (
    provide_archive_cleanup_service,
    provide_auto_index_service,
    provide_embeddings,
    provide_ingestion_service,
    provide_redis_client,
    provide_semantic_cache_service,
    provide_token_provider,
    provide_auth_service,
)
from app.domain.tools.init import register_tools
from app.domain.tools.tool_registry import tool_registry
from app.infrastructure.db.postgres_client import close_db_pool, create_db_pool
from app.infrastructure.secrets.azure_key_vault import AzureKeyVaultSecretsProvider

logger = logging.getLogger(__name__)

_SENSITIVE_ENV_NAMES = (
    "AZURE_OPENAI_API_KEY",
    "AZURE_BLOB_CONNECTION_STRING",
    "AZURE_STORAGE_ACCOUNT_KEY",
    "AZURE_CLIENT_SECRET",
    "JWT_SECRET_KEY",
    "POSTGRES_PASSWORD",
    "REDIS_PASSWORD",
    "EXTERNAL_API_1_API_KEY",
    "EXTERNAL_API_1_AUTH_TOKEN",
    "EXTERNAL_API_2_API_KEY",
    "EXTERNAL_API_2_AUTH_TOKEN",
)


def _secret_name_for(env_name: str) -> str | None:
    explicit_name = os.getenv(f"{env_name}_SECRET_NAME")
    if explicit_name:
        return explicit_name
    current_value = os.getenv(env_name)
    if current_value and not current_value.startswith("<REPLACE_WITH_"):
        return current_value if os.getenv("SECRETS_BACKEND", "env").strip().lower() == "azure_key_vault" else None
    if current_value and current_value.startswith("<REPLACE_WITH_"):
        return current_value.strip("<>").replace("REPLACE_WITH_", "").replace("_SECRET_NAME", "")
    return None


async def _load_secrets_from_key_vault() -> None:
    if os.getenv("SECRETS_BACKEND", "env").strip().lower() != "azure_key_vault":
        return
    provider = AzureKeyVaultSecretsProvider()
    loaded: list[str] = []
    for env_name in _SENSITIVE_ENV_NAMES:
        secret_name = _secret_name_for(env_name)
        if not secret_name:
            continue
        secret_value = await provider.get_secret(secret_name)
        os.environ[env_name] = secret_value
        loaded.append(env_name)
    clear_settings_cache()
    logger.info("secrets_loaded_from_key_vault", extra={"secret_count": len(loaded), "secret_envs": loaded})


def bootstrap_runtime_environment() -> None:
    load_dotenv(override=False)
    if os.getenv("SECRETS_BACKEND", "env").strip().lower() != "azure_key_vault":
        clear_settings_cache()
        return
    asyncio.run(_load_secrets_from_key_vault())


async def ensure_runtime_environment() -> None:
    load_dotenv(override=False)
    if os.getenv("SECRETS_BACKEND", "env").strip().lower() == "azure_key_vault":
        await _load_secrets_from_key_vault()
    else:
        clear_settings_cache()


async def _start_semantic_cache_warmup(background_tasks: list[asyncio.Task]) -> None:
    settings = get_settings()
    scopes = list(getattr(settings, "semantic_cache_warmup_scopes", []) or [])
    if not scopes:
        return
    service = provide_semantic_cache_service()
    if service is None or not hasattr(service, "warm_up"):
        return
    task = asyncio.create_task(service.warm_up(scopes))
    background_tasks.append(task)
    logger.info("semantic_cache_warmup_started", extra={"scope_count": len(scopes)})


def _required_env_values(settings) -> dict[str, object]:
    return {
        "AZURE_OPENAI_ENDPOINT": settings.azure_openai_endpoint,
        "AZURE_OPENAI_API_KEY": settings.azure_openai_api_key,
        "AZURE_OPENAI_DEPLOYMENT": settings.azure_openai_deployment,
        "AZURE_EMBEDDINGS_DEPLOYMENT": settings.azure_embeddings_deployment,
        "AZURE_BLOB_CONNECTION_STRING": settings.azure_blob_connection_string,
        "AZURE_BLOB_CONTAINER": settings.azure_blob_container,
        "POSTGRES_DSN": settings.postgres_dsn,
        "POSTGRES_PASSWORD": settings.postgres_password,
        "REDIS_PASSWORD": settings.redis_password,
        "JWT_SECRET_KEY": getattr(settings, "jwt_secret_key", None),
    }


def _validate_settings(settings) -> None:
    missing = [name for name, value in _required_env_values(settings).items() if not value]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {missing}. Check your environment or secret backend configuration."
        )
    logger.info("settings_validation_passed")


async def _release_lock(redis_client, key: str, acquired: bool) -> None:
    if acquired and redis_client and getattr(redis_client, "enabled", False):
        await redis_client._client.delete(key)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await ensure_runtime_environment()
    settings = get_settings()
    setup_logging(level=settings.log_level, use_json=settings.log_format == "json")

    logger.info(
        "app_starting",
        extra={
            "app_env": settings.app_env,
            "llm_provider": settings.config.get("llm", {}).get("provider"),
            "vector_store": settings.config.get("vector_store", {}).get("provider"),
            "postgres_db": settings.postgres_db,
            "auth_provider": getattr(settings, "auth_provider", "local"),
            "log_format": settings.log_format,
        },
    )

    _validate_settings(settings)
    register_tools()
    logger.info("tools_registered", extra={"tools": tool_registry.list_tools()})

    await create_db_pool(dsn=settings.postgres_dsn, min_size=2, max_size=10)
    logger.info("postgres_pool_ready")

    try:
        from app.domain.services.user_seed_service import hash_plain_text_passwords

        await hash_plain_text_passwords()
        logger.info("user_seed_complete")
    except Exception:
        logger.exception("user_seed_failed")
        raise

    redis_client = None
    try:
        redis_client = provide_redis_client()
        if redis_client is None:
            logger.info("redis_skipped", extra={"reason": "redis_disabled"})
        else:
            logger.info("redis_ready", extra={"connected": await redis_client.ping()})
    except Exception:
        logger.exception("redis_startup_check_failed")

    provide_auth_service()
    logger.info("auth_service_ready", extra={"provider": provide_token_provider().get_provider_name()})

    if settings.archive_cleanup_enabled and settings.archive_cleanup_run_on_startup:
        lock_key = "startup:archive_cleanup_lock"
        acquired = False
        try:
            if redis_client and getattr(redis_client, "enabled", False):
                acquired = bool(await redis_client._client.set(lock_key, "1", nx=True, ex=300))
            else:
                acquired = True
            if acquired:
                await provide_archive_cleanup_service().run_cleanup()
            else:
                logger.info("archive_cleanup_skipped", extra={"reason": "another_worker_is_cleaning"})
        except Exception:
            logger.exception("archive_cleanup_failed")
        finally:
            await _release_lock(redis_client, lock_key, acquired)

    startup_ingestion_enabled = (
        settings.enable_startup_ingestion
        or os.getenv("ENABLE_STARTUP_INGESTION", "false").lower() == "true"
    )
    reset_vs_on_startup = os.getenv("RESET_VECTOR_STORE_ON_STARTUP", "false").lower() == "true"

    if startup_ingestion_enabled and reset_vs_on_startup:
        lock_key = "startup:vector_store_reset_lock"
        acquired = False
        try:
            if redis_client and getattr(redis_client, "enabled", False):
                acquired = bool(await redis_client._client.set(lock_key, "1", nx=True, ex=120))
            else:
                acquired = True
            if acquired:
                from app.infrastructure.vector_store.vector_store_factory import reset_vector_store_collection

                logger.info("vector_store_reset_starting")
                reset_vector_store_collection()
                logger.info("vector_store_reset_complete")
            else:
                logger.info("vector_store_reset_skipped", extra={"reason": "another_worker_is_resetting"})
        except Exception:
            logger.exception("vector_store_reset_failed")
        finally:
            await _release_lock(redis_client, lock_key, acquired)

    if startup_ingestion_enabled:
        lock_key = "startup:ingestion_lock"
        acquired = False
        try:
            if redis_client and getattr(redis_client, "enabled", False):
                acquired = bool(await redis_client._client.set(lock_key, "1", nx=True, ex=300))
            else:
                acquired = True
            if acquired:
                logger.info("rag_ingestion_started")
                await provide_ingestion_service().ingest_from_blob()
                logger.info("rag_ingestion_completed")
            else:
                logger.info("rag_ingestion_skipped", extra={"reason": "another_worker_is_ingesting"})
        except Exception as exc:
            logger.error("rag_ingestion_failed", extra={"error": str(exc)})
        finally:
            await _release_lock(redis_client, lock_key, acquired)
    else:
        logger.info("rag_ingestion_skipped", extra={"reason": "disabled"})

    auto_index_service = None
    try:
        auto_index_service = provide_auto_index_service()
        if auto_index_service and getattr(settings, "auto_index_run_on_startup", False):
            await auto_index_service.start()
            logger.info("auto_index_service_started")
    except Exception:
        logger.exception("auto_index_service_failed")

    background_tasks: list[asyncio.Task] = []
    await _start_semantic_cache_warmup(background_tasks)

    logger.info("app_ready", extra={"status": "accepting_requests"})
    try:
        yield
    finally:
        logger.info("app_shutting_down")
        for task in background_tasks:
            if not task.done():
                task.cancel()
        if auto_index_service:
            try:
                await auto_index_service.stop()
                logger.info("auto_index_service_stopped")
            except Exception:
                logger.exception("auto_index_service_shutdown_failed")
        if redis_client is not None:
            try:
                await redis_client.close()
                logger.info("redis_closed")
            except Exception:
                logger.exception("redis_shutdown_failed")
        try:
            await close_db_pool()
            logger.info("postgres_pool_closed")
        except Exception:
            logger.exception("postgres_shutdown_failed")
