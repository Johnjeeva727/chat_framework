from __future__ import annotations

from functools import lru_cache

from app.core.settings import get_settings
from app.infrastructure.secrets.base import BaseSecretsProvider
from app.infrastructure.secrets.env_secrets import EnvSecretsProvider


def _resolve_secrets_provider() -> str:
    settings = get_settings()
    configured = str(getattr(settings, "secrets_backend", "env") or "env").strip().lower()
    if configured:
        return configured
    cfg = settings.config or {}
    secrets_cfg = cfg.get("secrets", {}) if isinstance(cfg.get("secrets"), dict) else {}
    provider = (secrets_cfg.get("provider") or "env").strip().lower()

    aliases = {
        "environment": "env",
        "keyvault": "azure_key_vault",
        "azure": "azure_key_vault",
    }
    return aliases.get(provider, provider)


@lru_cache
def get_secrets_provider() -> BaseSecretsProvider:
    provider = _resolve_secrets_provider()

    if provider == "env":
        return EnvSecretsProvider()

    if provider == "azure_key_vault":
        from app.infrastructure.secrets.azure_key_vault import AzureKeyVaultSecretsProvider
        return AzureKeyVaultSecretsProvider()

    raise ValueError(f"Unsupported secrets provider: {provider}")
