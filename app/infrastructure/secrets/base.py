from __future__ import annotations

from abc import ABC, abstractmethod


class BaseSecretsProvider(ABC):
    @abstractmethod
    async def get_secret(self, name: str) -> str:
        raise NotImplementedError