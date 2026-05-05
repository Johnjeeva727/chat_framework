from __future__ import annotations
 
import logging
from typing import List, Sequence
 
from openai import AsyncAzureOpenAI
 
from app.core.settings import get_settings
from app.infrastructure.cache.cache_keys import embedding_key
from app.infrastructure.cache.cache_manager import CacheManager
from app.infrastructure.cache.redis_client_impl import AsyncRedisClient
from app.infrastructure.embeddings.base import BaseEmbeddings
 
logger = logging.getLogger(__name__)
 
 
class AzureEmbeddings(BaseEmbeddings):
    """
    Azure OpenAI embeddings provider.
 
    Features:
    - Async support
    - Batch embeddings
    - Single query embedding
    - Redis-backed embedding cache for single-text lookups
    - Logging and config validation
    """
 
    def __init__(self) -> None:
        settings = get_settings()
 
        if not settings.azure_openai_endpoint:
            raise ValueError("AZURE_OPENAI_ENDPOINT is not configured")
 
        if not settings.azure_openai_api_key:
            raise ValueError("AZURE_OPENAI_API_KEY is not configured")
 
        if not settings.azure_openai_api_version:
            raise ValueError("AZURE_OPENAI_API_VERSION is not configured")
 
        if not settings.azure_embeddings_deployment:
            raise ValueError("AZURE_EMBEDDINGS_DEPLOYMENT is not configured")
 
        self.client = AsyncAzureOpenAI(
            azure_endpoint=settings.azure_openai_endpoint,
            api_key=settings.azure_openai_api_key,
            api_version=settings.azure_openai_api_version,
        )
 
        self.deployment = settings.azure_embeddings_deployment
        self._cache = CacheManager(AsyncRedisClient())
        self._embedding_ttl = settings.cache_embedding_ttl_seconds
        self._model_name = settings.azure_embeddings_deployment
 
        logger.info("[AzureEmbeddings] Initialized successfully")
 
    async def _real_embed_call(self, text: str) -> List[float]:
        """
        Actual Azure OpenAI embedding call for a single text.
        """
        response = await self.client.embeddings.create(
            model=self.deployment,
            input=[text],
        )
        return response.data[0].embedding
 
    async def embed_text(self, text: str) -> List[float]:
        """
        Embed a single text with Redis cache.
        Used as the canonical single-text embedding path.
        """
        if not text or not text.strip():
            logger.warning("[AzureEmbeddings] Empty text received")
            return []
 
        cleaned_text = text.strip()
        key = embedding_key(cleaned_text, self._model_name)
 
        try:
            cached = await self._cache.get_json(key)
            if cached is not None:
                logger.info(
                    "embedding_cache_hit",
                    extra={"cache_key": key},
                )
                return cached
        except Exception:
            logger.exception("[AzureEmbeddings] Cache read failed")
 
        logger.info(
            "embedding_cache_miss",
            extra={"cache_key": key},
        )
 
        try:
            embedding = await self._real_embed_call(cleaned_text)
        except Exception as e:
            logger.error(f"[AzureEmbeddings] embed_text failed: {str(e)}")
            return []
 
        try:
            await self._cache.set_json(
                key,
                embedding,
                ttl_seconds=self._embedding_ttl,
            )
            logger.info(
                "embedding_cache_set",
                extra={
                    "cache_key": key,
                    "ttl_seconds": self._embedding_ttl,
                },
            )
        except Exception:
            logger.exception("[AzureEmbeddings] Cache write failed")
 
        return embedding
 
    async def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """
        Embed multiple documents.
        For batch ingestion, direct Azure call is preferred over per-item cache.
        """
        if not texts:
            logger.warning("[AzureEmbeddings] Empty document list received")
            return []
 
        cleaned_texts = [t.strip() for t in texts if t and t.strip()]
        if not cleaned_texts:
            return []
 
        try:
            response = await self.client.embeddings.create(
                model=self.deployment,
                input=list(cleaned_texts),
            )
 
            embeddings = [item.embedding for item in response.data]
 
            logger.debug(f"[AzureEmbeddings] Embedded {len(embeddings)} documents")
            return embeddings
 
        except Exception as e:
            logger.error(f"[AzureEmbeddings] embed_documents failed: {str(e)}")
            return []
 
    async def embed_query(self, text: str) -> List[float]:
        """
        Embed a single query.
        Reuses embed_text so query embeddings are cached too.
        """
        return await self.embed_text(text)