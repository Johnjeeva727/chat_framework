from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from app.infrastructure.storage.base import BaseStorageProvider
from azure.storage.blob.aio import BlobServiceClient

from app.core.settings import get_settings
from app.infrastructure.parsers.parser_factory import CONTENT_TYPE_MAP, MIME_TO_CONTENT_TYPE

logger = logging.getLogger(__name__)


class AzureBlobStorageProvider(BaseStorageProvider):
    """
    Azure Blob Storage Provider (RAG-ready)

    Step 4 responsibilities:
    - list blobs
    - download blobs
    - fetch Azure blob custom metadata
    - extract config-driven document metadata
    """

    def __init__(self) -> None:
        settings = get_settings()

        self.connection_string = settings.azure_blob_connection_string
        self.container_name = settings.azure_blob_container
        self._sort_key = str(getattr(settings, "blob_list_sort_key", "source") or "source")

        if not self.connection_string or not self.container_name:
            raise ValueError(
                "Azure Blob requires AZURE_BLOB_CONNECTION_STRING and AZURE_BLOB_CONTAINER"
            )

        self._service_client = BlobServiceClient.from_connection_string(
            self.connection_string
        )
        self._container_client = self._service_client.get_container_client(
            self.container_name
        )
        logger.info(
            "[BlobStorage] Initialized successfully for container=%s",
            self.container_name,
        )

    # =========================================================
    # BASIC STORAGE OPERATIONS
    # =========================================================

    async def put_bytes(
        self,
        path: str,
        data: bytes,
        *,
        content_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        blob = self._container_client.get_blob_client(path)
        await blob.upload_blob(
            data,
            overwrite=True,
            metadata=metadata,
            content_type=content_type,
        )
        return self.build_uri(path)

    async def get_bytes(self, path: str) -> bytes:
        blob = self._container_client.get_blob_client(path)
        downloader = await blob.download_blob()
        return await downloader.readall()

    async def delete(self, path: str) -> None:
        blob = self._container_client.get_blob_client(path)
        await blob.delete_blob(delete_snapshots="include")

    async def exists(self, path: str) -> bool:
        blob = self._container_client.get_blob_client(path)
        return await blob.exists()

    def build_uri(self, path: str) -> str:
        return f"{self.container_name}/{path}"

    async def list_documents(self) -> List[Dict[str, Any]]:
        docs: List[Dict[str, Any]] = []

        async for blob in self._container_client.list_blobs(include=["metadata"]):
            blob_client = self._container_client.get_blob_client(blob.name)
            properties = await blob_client.get_blob_properties()
            metadata = dict(blob.metadata or {})
            content_type = self._resolve_content_type(
                blob_name=blob.name,
                metadata=metadata,
                properties_content_type=getattr(
                    getattr(properties, "content_settings", None),
                    "content_type",
                    None,
                ),
            )
            docs.append(
                {
                    "source": blob.name,
                    "file_name": blob.name.split("/")[-1],
                    "metadata": {
                        **metadata,
                        **({"content_type": content_type} if content_type else {}),
                    },
                    "etag": getattr(blob, "etag", None),
                    "last_modified": str(getattr(blob, "last_modified", "")),
                }
            )

        docs.sort(key=lambda item: self._document_sort_value(item))
        logger.info("[AzureBlobStorageProvider] Listed blobs=%s", len(docs))
        return docs

    async def download_document(self, source: str) -> bytes:
        blob_client = self._container_client.get_blob_client(source)
        downloader = await blob_client.download_blob()
        content = await downloader.readall()
        return content


    

    # =========================================================
    # RAG METHODS
    # =========================================================

    async def list_blobs(self, prefix: Optional[str] = None) -> List[str]:
        blob_names: List[str] = []

        async for blob in self._container_client.list_blobs(name_starts_with=prefix):
            blob_names.append(blob.name)

        logger.info("[BlobStorage] Found %s blobs", len(blob_names))
        return blob_names

    async def load_documents(self, prefix: Optional[str] = None) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []

        async for blob in self._container_client.list_blobs(name_starts_with=prefix):
            try:
                blob_name = blob.name
                blob_client = self._container_client.get_blob_client(blob_name)

                properties = await blob_client.get_blob_properties()
                downloader = await blob_client.download_blob()
                content = await downloader.readall()

                properties_content_type = getattr(
                    getattr(properties, "content_settings", None),
                    "content_type",
                    None,
                )
                custom_metadata = dict(properties.metadata or {})
                resolved_content_type = self._resolve_content_type(
                    blob_name=blob_name,
                    metadata=custom_metadata,
                    properties_content_type=properties_content_type,
                )

                metadata = {
                    **custom_metadata,
                    "source": blob_name,
                    "file_name": blob_name.split("/")[-1],
                    "content_type": resolved_content_type,
                    "blob_path": blob_name,
                    "blob_last_modified": (
                        properties.last_modified.isoformat()
                        if properties.last_modified
                        else None
                    ),
                    "blob_etag": getattr(properties, "etag", None),
                }

                documents.append(
                    {
                        "content": content,
                        "metadata": metadata,
                    }
                )

                logger.info(
                    "[BlobStorage] Loaded blob=%s metadata=%s",
                    blob_name,
                    {
                        "content_type": metadata.get("content_type"),
                        "blob_path": metadata.get("blob_path"),
                    },
                )

            except Exception:
                logger.exception("[BlobStorage] Failed loading blob: %s", blob.name)

        documents.sort(key=lambda item: self._document_sort_value(item))
        logger.info(
            "[BlobStorage] Loaded %s documents from container=%s",
            len(documents),
            self.container_name,
        )
        return documents

    def _document_sort_value(self, document: Dict[str, Any]) -> str:
        metadata = document.get("metadata", {}) or {}
        if self._sort_key == "source":
            return str(document.get("source") or metadata.get("source") or "")
        return str(metadata.get(self._sort_key) or document.get(self._sort_key) or metadata.get("source") or document.get("source") or "")

    def _resolve_content_type(
        self,
        *,
        blob_name: str,
        metadata: Dict[str, Any],
        properties_content_type: str | None,
    ) -> str | None:
        candidates = [
            properties_content_type,
            metadata.get("content_type"),
            self._guess_extension(blob_name),
        ]
        for candidate in candidates:
            normalized = self._normalize_content_type(candidate)
            if normalized:
                return normalized
        return None

    def _normalize_content_type(self, value: Any) -> str | None:
        raw = str(value or "").strip().lower()
        if not raw:
            return None
        if ";" in raw:
            raw = raw.split(";", 1)[0].strip()
        if raw in MIME_TO_CONTENT_TYPE:
            return raw
        if raw in CONTENT_TYPE_MAP:
            return raw
        return None

    def _guess_extension(self, blob_name: str) -> str | None:
        if "." not in blob_name:
            return None
        extension = blob_name.rsplit(".", 1)[-1].lower()
        return extension if extension in CONTENT_TYPE_MAP else None
