from __future__ import annotations

import os

from app.infrastructure.secrets.base import BaseSecretsProvider


class EnvSecretsProvider(BaseSecretsProvider):
    async def get_secret(self, name: str) -> str:
        value = os.getenv(name)
        if value is None:
            raise KeyError(f"Secret not found in environment: {name}")
        return value