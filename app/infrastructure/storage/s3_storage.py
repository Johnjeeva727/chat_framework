# app/infrastructure/storage/s3_storage.py placeholder
from __future__ import annotations

from typing import Any

from app.core.settings import get_settings
from app.infrastructure.storage.base import BaseStorageProvider


class S3StorageProvider(BaseStorageProvider):
    def __init__(self) -> None:
        settings = get_settings()
        cfg = settings.config or {}
        storage_cfg = cfg.get("storage", {}) if isinstance(cfg.get("storage"), dict) else {}

        self.bucket_name = storage_cfg.get("s3_bucket")
        self.region = storage_cfg.get("aws_region")

        if not self.bucket_name:
            raise ValueError("S3 storage requires 'storage.s3_bucket'")

        try:
            import boto3
        except Exception as exc:
            raise ImportError("boto3 is required for S3StorageProvider") from exc

        self.client = boto3.client(
            "s3",
            region_name=self.region,
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
        )

    async def put_bytes(
        self,
        path: str,
        data: bytes,
        *,
        content_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        extra_args = {}
        if content_type:
            extra_args["ContentType"] = content_type
        if metadata:
            extra_args["Metadata"] = metadata

        self.client.put_object(
            Bucket=self.bucket_name,
            Key=path,
            Body=data,
            **extra_args,
        )
        return self.build_uri(path)

    async def get_bytes(self, path: str) -> bytes:
        response = self.client.get_object(Bucket=self.bucket_name, Key=path)
        return response["Body"].read()

    async def delete(self, path: str) -> None:
        self.client.delete_object(Bucket=self.bucket_name, Key=path)

    async def exists(self, path: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket_name, Key=path)
            return True
        except Exception:
            return False

    def build_uri(self, path: str) -> str:
        return f"s3://{self.bucket_name}/{path}"