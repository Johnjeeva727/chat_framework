from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable, Dict

from fastapi import APIRouter, Response

from app.core.dependency_injection import (
    provide_cache_metrics_service,
    provide_metrics_provider,
    provide_redis_client,
    provide_storage_provider,
    provide_vector_store,
)
from app.core.settings import get_settings
from app.observability.metrics import get_metrics_snapshot

router = APIRouter(tags=["Health"])
logger = logging.getLogger(__name__)


async def _run_component_check(
    name: str,
    check: Callable[[], Awaitable[Dict[str, Any]]],
    timeout_seconds: float,
) -> Dict[str, Any]:
    try:
        result = await asyncio.wait_for(check(), timeout=timeout_seconds)
    except Exception as exc:
        logger.warning("health_component_failed", extra={"component": name, "error": str(exc)}, exc_info=True)
        return {"status": "error", "error": str(exc)}
    return result


async def _vector_store_health() -> Dict[str, Any]:
    store = provide_vector_store()
    count_callable = getattr(store, "count", None)
    if not callable(count_callable):
        return {"status": "ok", "detail": "count_not_supported"}
    count_value = count_callable()
    if asyncio.iscoroutine(count_value):
        count_value = await count_value
    return {"status": "ok", "count": int(count_value)}


async def _redis_health() -> Dict[str, Any]:
    redis_client = provide_redis_client()
    if redis_client is None:
        return {"status": "skipped", "detail": "redis_disabled"}
    redis_ok = await redis_client.ping()
    return {
        "status": "ok" if redis_ok else "error",
        "connected": bool(redis_ok),
    }


async def _blob_storage_health() -> Dict[str, Any]:
    storage = provide_storage_provider()
    container_name = getattr(storage, "container_name", None)
    container_client = getattr(storage, "_container_client", None)
    if container_client is not None:
        await container_client.get_container_properties()
        return {"status": "ok", "container": container_name}
    return {"status": "ok", "detail": "provider_initialized"}


async def _build_health_payload() -> Dict[str, Any]:
    settings = get_settings()
    timeout_seconds = float(settings.health_check_timeout_seconds)
    components = {
        "vector_store": await _run_component_check("vector_store", _vector_store_health, timeout_seconds),
        "redis": await _run_component_check("redis", _redis_health, timeout_seconds),
        "blob_storage": await _run_component_check("blob_storage", _blob_storage_health, timeout_seconds),
    }
    statuses = {name: details.get("status") for name, details in components.items()}
    if any(status == "error" for status in statuses.values()):
        overall = "unhealthy"
    elif any(status == "skipped" for status in statuses.values()):
        overall = "degraded"
    else:
        overall = "ok"

    settings_payload = settings.model_dump()
    has_external_api = any(
        value
        for key, value in settings_payload.items()
        if key.endswith("_base_url")
    )

    return {
        "status": overall,
        "service": "enterprise-chatbot",
        "env": settings.app_env,
        "components": components,
        "external_api_configured": bool(has_external_api),
    }


@router.get("/health")
async def health_check(response: Response) -> Dict[str, Any]:
    payload = await _build_health_payload()
    if payload["status"] == "unhealthy":
        response.status_code = 503
    return payload


@router.get("/health/deep")
async def deep_health_check(response: Response) -> Dict[str, Any]:
    payload = await _build_health_payload()
    if payload["status"] == "unhealthy":
        response.status_code = 503
    return payload


@router.get("/metrics")
async def metrics_endpoint() -> Dict[str, Any]:
    return {
        "legacy_metrics": get_metrics_snapshot(),
        "provider_metrics": provide_metrics_provider().snapshot(),
        "cache_metrics": provide_cache_metrics_service().snapshot(),
    }
