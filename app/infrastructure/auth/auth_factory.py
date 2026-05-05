from __future__ import annotations

from functools import lru_cache

from app.core.settings import get_settings
from app.infrastructure.auth.base import BaseAuthProvider
from app.infrastructure.auth.azure_ad import AzureADAuthProvider
from app.infrastructure.auth.local_auth import LocalAuthProvider


def _resolve_auth_provider() -> str:
    cfg = get_settings().config or {}
    auth_cfg = cfg.get("auth", {}) if isinstance(cfg.get("auth"), dict) else {}
    provider = (auth_cfg.get("provider") or "local").strip().lower()

    aliases = {
        "azure": "azure_ad",
        "azure-ad": "azure_ad",
        "entra": "azure_ad",
    }
    return aliases.get(provider, provider)


@lru_cache
def get_auth_provider() -> BaseAuthProvider:
    provider = _resolve_auth_provider()

    if provider == "local":
        return LocalAuthProvider()

    if provider == "azure_ad":
        return AzureADAuthProvider()

    raise ValueError(f"Unsupported auth provider: {provider}")