from __future__ import annotations
 
import logging
  
from app.core.settings import get_settings
from app.infrastructure.embeddings.base import BaseEmbeddings
 
logger = logging.getLogger(__name__)
 
 
def get_embeddings() -> BaseEmbeddings:
    """
    Embedding provider factory.
 
    Supports:
    - Azure (default)
    - Future: OpenAI / Bedrock / Local
 
    Config example:
    {
        "embeddings": {
            "provider": "azure"
        }
    }
    """
    settings = get_settings()
    config = settings.config or {}
 
    embeddings_cfg = (
        config.get("embeddings", {})
        if isinstance(config.get("embeddings"), dict)
        else {}
    )
    provider = embeddings_cfg.get("provider", "azure").lower()
 
    logger.info(f"[EmbeddingFactory] Using provider: {provider}")
 
    # =========================================================
    # AZURE
    # =========================================================
    if provider in ["azure", "azure_openai"]:
        from app.infrastructure.embeddings.azure_embeddings import AzureEmbeddings

        return AzureEmbeddings()
 
    # =========================================================
    # FUTURE EXTENSIONS
    # =========================================================
    # elif provider == "openai":
    #     return OpenAIEmbeddings()
    #
    # elif provider == "bedrock":
    #     return BedrockEmbeddings()
    #
    # elif provider == "local":
    #     return LocalEmbeddings()
 
    # =========================================================
    # FALLBACK
    # =========================================================
    logger.warning(
        f"[EmbeddingFactory] Unknown provider '{provider}', defaulting to AzureEmbeddings"
    )
    from app.infrastructure.embeddings.azure_embeddings import AzureEmbeddings

    return AzureEmbeddings()
