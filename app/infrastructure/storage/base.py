from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseStorageProvider(ABC):
    """
    Provider-agnostic object storage contract.

    Works for:
    - Azure Blob
    - S3
    - local filesystem
    """

    @abstractmethod
    async def put_bytes(
        self,
        path: str,
        data: bytes,
        *,
        content_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    async def get_bytes(self, path: str) -> bytes:
        raise NotImplementedError

    @abstractmethod
    async def delete(self, path: str) -> None:
        raise NotImplementedError

    @abstractmethod
    async def exists(self, path: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def build_uri(self, path: str) -> str:
        raise NotImplementedError

    @abstractmethod
    async def list_documents(self) -> List[Dict[str, Any]]:
        raise NotImplementedError

    @abstractmethod
    async def download_document(self, source: str) -> bytes:
        raise NotImplementedError
