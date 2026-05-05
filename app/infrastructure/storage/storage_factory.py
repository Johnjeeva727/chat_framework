from __future__ import annotations

from functools import lru_cache

from app.core.settings import get_settings
from app.infrastructure.storage.base import BaseStorageProvider
from app.infrastructure.storage.local_storage import LocalStorageProvider


def _resolve_storage_provider() -> str:
    cfg = get_settings().config or {}
    storage_cfg = cfg.get("storage", {}) if isinstance(cfg.get("storage"), dict) else {}
    provider = (storage_cfg.get("provider") or "local").strip().lower()

    aliases = {
        "filesystem": "local",
        "local_filesystem": "local",
        "azure": "azure_blob",
        "blob": "azure_blob",
        "azure-blob": "azure_blob",
    }
    return aliases.get(provider, provider)


@lru_cache
def get_storage_provider() -> BaseStorageProvider:
    provider = _resolve_storage_provider()

    if provider == "local":
        return LocalStorageProvider()

    if provider == "azure_blob":
        from app.infrastructure.storage.blob_storage import AzureBlobStorageProvider
        return AzureBlobStorageProvider()

    if provider == "s3":
        from app.infrastructure.storage.s3_storage import S3StorageProvider
        return S3StorageProvider()

    raise ValueError(f"Unsupported storage provider: {provider}")