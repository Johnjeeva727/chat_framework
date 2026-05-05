from __future__ import annotations

import logging
from functools import lru_cache

from app.core.settings import get_settings
from app.infrastructure.llm.base import BaseLLM

logger = logging.getLogger(__name__)


def _normalize_provider(provider: str | None, default: str = "azure_openai") -> str:
    value = (provider or default).strip().lower()

    aliases = {
        "azure": "azure_openai",
        "azure-openai": "azure_openai",
        "openai-api": "openai",
        "aws-bedrock": "bedrock",
        "aws_bedrock": "bedrock",
    }

    return aliases.get(value, value)


def _resolve_llm_provider(purpose: str = "default") -> str:
    settings = get_settings()
    cfg = settings.config

    if not isinstance(cfg, dict):
        raise ValueError("Invalid LLM config. Expected dict.")

    llm_cfg = cfg.get("llm", {})

    if purpose == "intent":
        provider = llm_cfg.get("intent_provider") or llm_cfg.get("provider")
    else:
        provider = llm_cfg.get("provider")

    provider = _normalize_provider(provider, default="azure_openai")

    logger.info(f"[LLM Factory] Resolved provider: {provider} (purpose={purpose})")

    return provider


def _build_kwargs_for_purpose(purpose: str) -> dict:
    if purpose == "intent":
        return {
            "temperature": 0,
            "max_retries": 2,
        }
    return {}


# 🔥 CACHE PER PROVIDER (NOT PER PURPOSE)
@lru_cache
def _get_cached_llm(provider: str) -> BaseLLM:
    logger.info(f"[LLM Factory] Initializing LLM provider: {provider}")

    if provider == "azure_openai":
        from app.infrastructure.llm.azure_openai import AzureOpenAILLM
        settings = get_settings()
        return AzureOpenAILLM(temperature=settings.llm_default_temperature)

    if provider == "openai":
        from app.infrastructure.llm.openai import OpenAILLM
        return OpenAILLM()

    if provider == "bedrock":
        from app.infrastructure.llm.bedrock import BedrockLLM
        return BedrockLLM()

    raise ValueError(f"Unsupported LLM provider: {provider}")


def get_llm(purpose: str = "default") -> BaseLLM:
    provider = _resolve_llm_provider(purpose)
    kwargs = _build_kwargs_for_purpose(purpose)

    llm = _get_cached_llm(provider)

    # Apply runtime config if needed
    if kwargs:
        logger.info(f"[LLM Factory] Applying kwargs for {purpose}: {kwargs}")

        # Optional: if your LLM supports dynamic config
        if hasattr(llm, "configure"):
            llm.configure(**kwargs)

    return llm
