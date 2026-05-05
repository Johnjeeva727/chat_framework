from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from app.core.settings import get_settings
from app.infrastructure.storage.base import BaseStorageProvider


class LocalStorageProvider(BaseStorageProvider):
    def __init__(self, root_dir: str | None = None) -> None:
        settings = get_settings()
        cfg = settings.config or {}
        storage_cfg = cfg.get("storage", {}) if isinstance(cfg.get("storage"), dict) else {}

        configured_root = storage_cfg.get("local_root_dir") or "./data/storage"
        self.root_dir = Path(root_dir or configured_root)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_path(self, path: str) -> Path:
        clean = path.lstrip("/").replace("..", "")
        full = self.root_dir / clean
        full.parent.mkdir(parents=True, exist_ok=True)
        return full

    async def put_bytes(
        self,
        path: str,
        data: bytes,
        *,
        content_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        target = self._resolve_path(path)
        target.write_bytes(data)
        return self.build_uri(path)

    async def get_bytes(self, path: str) -> bytes:
        return self._resolve_path(path).read_bytes()

    async def delete(self, path: str) -> None:
        target = self._resolve_path(path)
        if target.exists():
            target.unlink()

    async def exists(self, path: str) -> bool:
        return self._resolve_path(path).exists()

    def build_uri(self, path: str) -> str:
        return str(self._resolve_path(path).resolve())

    async def list_documents(self) -> List[Dict[str, Any]]:
        documents: List[Dict[str, Any]] = []
        for file_path in self.root_dir.rglob("*"):
            if not file_path.is_file():
                continue
            relative = file_path.relative_to(self.root_dir).as_posix()
            documents.append(
                {
                    "source": relative,
                    "metadata": {
                        "file_name": file_path.name,
                        "content_type": file_path.suffix.lstrip("."),
                    },
                }
            )
        return documents

    async def download_document(self, source: str) -> bytes:
        return await self.get_bytes(source)
