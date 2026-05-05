from __future__ import annotations

from app.core.settings import get_settings
from app.infrastructure.secrets.base import BaseSecretsProvider


class AzureKeyVaultSecretsProvider(BaseSecretsProvider):
    def __init__(self) -> None:
        settings = get_settings()

        if not settings.azure_key_vault_url:
            raise ValueError("azure_key_vault_url is required for Azure Key Vault provider")

        try:
            from azure.identity.aio import DefaultAzureCredential
            from azure.keyvault.secrets.aio import SecretClient
        except Exception as exc:
            raise ImportError(
                "azure-identity and azure-keyvault-secrets are required "
                "for AzureKeyVaultSecretsProvider"
            ) from exc

        self.credential = DefaultAzureCredential()
        self.client = SecretClient(
            vault_url=settings.azure_key_vault_url,
            credential=self.credential,
        )

    async def get_secret(self, name: str) -> str:
        secret = await self.client.get_secret(name)
        return secret.value