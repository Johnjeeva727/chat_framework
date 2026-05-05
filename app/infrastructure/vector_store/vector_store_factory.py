from __future__ import annotations

import logging
import os
from functools import lru_cache

from app.core.settings import get_settings
from app.infrastructure.vector_store.base import BaseVectorStore
from app.infrastructure.vector_store.in_memory import InMemoryVectorStore

logger = logging.getLogger(__name__)


def _resolve_vector_store_config() -> dict:
    cfg = get_settings().config or {}
    vs_cfg = cfg.get("vector_store", {})
    if not isinstance(vs_cfg, dict):
        return {}
    return vs_cfg


def _resolve_vector_store_provider() -> str:
    vs_cfg = _resolve_vector_store_config()
    return (vs_cfg.get("provider") or "in_memory").lower().strip()


def reset_vector_store_collection() -> None:
    """
    Delete and recreate the ChromaDB collection.
    Called before startup ingestion to avoid stale/duplicate chunks
    that accumulate across docker --no-cache rebuilds.

    Set RESET_VECTOR_STORE_ON_STARTUP=true in .env to enable.
    No-op for in_memory (it's always fresh) and for other providers.
    """
    provider = _resolve_vector_store_provider()
    if provider not in ("chromadb", "chroma", "chroma_db"):
        return

    config = _resolve_vector_store_config()
    host = config.get("host", "localhost")
    port = int(config.get("port", 8000))
    collection_name = config.get("collection_name", "enterprise_policy_docs")

    try:
        import chromadb
        client = chromadb.HttpClient(host=host, port=port)
        client.heartbeat()

        existing = [c.name for c in client.list_collections()]
        if collection_name in existing:
            client.delete_collection(collection_name)
            logger.info(
                "vector_store_collection_reset",
                extra={"collection": collection_name, "host": host, "port": port},
            )
        else:
            logger.info(
                "vector_store_collection_not_found_skip_reset",
                extra={"collection": collection_name},
            )

        # Recreate so the app can immediately upsert into it
        client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Enterprise chatbot policy knowledge base"},
        )
        logger.info(
            "vector_store_collection_recreated",
            extra={"collection": collection_name},
        )
    except Exception:
        logger.exception(
            "vector_store_collection_reset_failed",
            extra={"host": host, "port": port, "collection": collection_name},
        )
        raise


@lru_cache
def get_vector_store() -> BaseVectorStore:
    provider = _resolve_vector_store_provider()
    config = _resolve_vector_store_config()

    logger.info(
        "vector_store_provider_resolved",
        extra={"provider": provider, "config": config},
    )

    if provider in ("in_memory", "in-memory", "memory"):
        return InMemoryVectorStore()

    if provider in ("chromadb", "chroma", "chroma_db"):
        from app.infrastructure.vector_store.chromadb_store import ChromaDBVectorStore

        return ChromaDBVectorStore(
            host=config.get("host", "localhost"),
            port=int(config.get("port", 8000)),
            collection_name=config.get("collection_name", "enterprise_policy_docs"),
        )

    if provider in ("azure_ai_search", "azure-ai-search", "azure_search", "aisearch"):
        try:
            from app.infrastructure.vector_store.azure_ai_search import AzureAISearchVectorStore
        except Exception as e:
            raise RuntimeError(
                "Vector store provider 'azure_ai_search' selected but not implemented yet."
            ) from e
        return AzureAISearchVectorStore()

    if provider == "pinecone":
        try:
            from app.infrastructure.vector_store.pinecone import PineconeVectorStore
        except Exception as e:
            raise RuntimeError(
                "Vector store provider 'pinecone' selected but not implemented yet."
            ) from e
        return PineconeVectorStore()

    if provider in ("opensearch", "open_search", "open-search"):
        try:
            from app.infrastructure.vector_store.opensearch import OpenSearchVectorStore
        except Exception as e:
            raise RuntimeError(
                "Vector store provider 'opensearch' selected but not implemented yet."
            ) from e
        return OpenSearchVectorStore()

    logger.warning("vector_store_provider_unknown_falling_back_to_in_memory", extra={"provider": provider})
    return InMemoryVectorStore()
