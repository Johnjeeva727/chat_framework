from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from typing import Any, Dict, List

from app.core.settings import get_settings
from app.domain.rag.chunking_strategy import ChunkingStrategy
from app.domain.services.document_version_resolver import DocumentVersionResolver
from app.domain.services.file_hash import compute_file_hash
from app.domain.services.index_registry import IndexRegistry
from app.infrastructure.embeddings.base import BaseEmbeddings
from app.infrastructure.metadata.metadata_extractor import MetadataExtractor
from app.infrastructure.parsers.parser_factory import CONTENT_TYPE_MAP, MIME_TO_CONTENT_TYPE, ParserFactory
from app.infrastructure.storage.blob_storage import AzureBlobStorageProvider
from app.infrastructure.vector_store.base import BaseVectorStore
from app.infrastructure.vector_store.metadata_schema import MetadataValidationError, validate_document_metadata

logger = logging.getLogger(__name__)


@dataclass
class IngestionDocument:
    id: str
    text: str
    metadata: Dict[str, Any]
    content_type: str | None = None


@dataclass
class SyncSummary:
    added: int = 0
    updated: int = 0
    deleted: int = 0
    skipped: int = 0


@dataclass
class IngestionResult:
    total_submitted: int
    successfully_indexed: int
    failed: List[str]
    skipped: List[str]


class IngestionService:
    def __init__(
        self,
        embeddings: BaseEmbeddings,
        store: BaseVectorStore,
        blob_storage: AzureBlobStorageProvider | None = None,
        parser_factory: ParserFactory | None = None,
        chunking_strategy: ChunkingStrategy | None = None,
        index_registry: IndexRegistry | None = None,
        version_resolver: DocumentVersionResolver | None = None,
        metadata_extractor: MetadataExtractor | None = None,
    ) -> None:
        self._embeddings = embeddings
        self._store = store
        self._blob = blob_storage
        self._parser_factory = parser_factory or ParserFactory()
        self._chunker = chunking_strategy or ChunkingStrategy()
        self._registry = index_registry or IndexRegistry()
        self._version_resolver = version_resolver or DocumentVersionResolver()
        self._metadata_extractor = metadata_extractor or MetadataExtractor()
        self._settings = get_settings()
        self._redis = None

    async def index_documents(
        self,
        docs: List[IngestionDocument],
        force_reindex: bool = False,
    ) -> IngestionResult:
        result = IngestionResult(
            total_submitted=len(docs),
            successfully_indexed=0,
            failed=[],
            skipped=[],
        )
        for doc in docs:
            try:
                indexed = await self.index_single_document(doc, force_reindex=force_reindex)
                if indexed:
                    result.successfully_indexed += 1
                else:
                    result.skipped.append(doc.id)
            except Exception:
                logger.exception("ingestion_document_failed", extra={"doc_id": doc.id})
                result.failed.append(doc.id)
        return result

    async def index_single_document(
        self,
        doc: IngestionDocument,
        force_reindex: bool = False,
    ) -> bool:
        logger.info("ingestion_started", extra={"doc_id": doc.id})
        metadata = dict(doc.metadata or {})
        source = str(metadata.get("source") or doc.id)
        if not metadata.get("file_name"):
            raise MetadataValidationError("file_name is required for direct document ingestion")
        content_type = (
            str(doc.content_type or metadata.get("content_type") or "txt").strip().lower()
        )
        metadata.update(
            {
                "source": source,
                "doc_id": doc.id,
                "parent_doc_id": doc.id,
                "file_name": metadata.get("file_name") or doc.id,
                "content_type": content_type,
                "org_id": self._extract_org_id(metadata),
            }
        )
        result = await self._ingest_document_bytes(
            source=source,
            content_bytes=(doc.text or "").encode("utf-8"),
            metadata=metadata,
            force_reindex=force_reindex,
        )
        return result["status"] in {"indexed", "reindexed"}

    async def sync_once(self) -> SyncSummary:
        logger.info("ingestion_sync_started")
        summary = SyncSummary()

        if not self._blob:
            raise ValueError("AzureBlobStorageProvider is not configured")

        await self._registry.load_from_redis()
        blobs = await self._blob.list_documents()
        if not blobs:
            logger.info("ingestion_sync_empty")
            return summary

        registry = self._registry.all()
        current_blob_keys: set[str] = set()

        for blob in blobs:
            blob_key = str(blob["source"])
            current_blob_keys.add(blob_key)
            content_bytes = await self._blob.download_document(blob_key)
            content_hash = compute_file_hash(content_bytes)
            existing = registry.get(blob_key)

            if existing is None:
                await self._ingest_single_blob(blob, content_bytes)
                summary.added += 1
                continue

            if existing.get("file_hash") != content_hash:
                await self._delete_document_chunks(blob_key)
                await self._ingest_single_blob(blob, content_bytes)
                summary.updated += 1
            else:
                summary.skipped += 1

        deleted_blob_keys = set(registry.keys()) - current_blob_keys
        for blob_key in deleted_blob_keys:
            await self._delete_document_chunks(blob_key)
            await self._registry.delete(blob_key)
            summary.deleted += 1

        logger.info(
            "ingestion_sync_completed",
            extra={
                "added": summary.added,
                "updated": summary.updated,
                "deleted": summary.deleted,
                "skipped": summary.skipped,
            },
        )
        return summary

    async def _ingest_single_blob(self, blob: dict, content_bytes: bytes) -> None:
        source = str(blob["source"])
        blob_metadata = blob.get("metadata", {}) or {}
        resolved_content_type = self._resolve_content_type(
            source=source,
            metadata=blob_metadata,
            allow_extension_fallback=True,
        )
        if not resolved_content_type:
            logger.warning(
                "ingestion_unresolved_content_type",
                extra={"source": source, "metadata_content_type": blob_metadata.get("content_type")},
            )
            return

        metadata = {
            **blob_metadata,
            "source": source,
            "file_name": blob_metadata.get("file_name") or source.split("/")[-1],
            "content_type": resolved_content_type,
            "blob_path": source,
            "blob_last_modified": blob.get("last_modified"),
            "blob_etag": blob.get("etag"),
            "org_id": self._extract_org_id({**blob_metadata, "source": source, "blob_path": source}),
        }
        await self._ingest_document_bytes(
            source=source,
            content_bytes=content_bytes,
            metadata=metadata,
        )

    async def _delete_document_chunks(self, source: str) -> None:
        entry = await self._registry.get(source) or {}
        chunk_ids = list(entry.get("chunk_ids", []) or [])
        if chunk_ids:
            await self._store.delete(chunk_ids)
            logger.info(
                "ingestion_deleted_document_chunks",
                extra={"source": source, "chunk_count": len(chunk_ids)},
            )

    async def ingest_from_blob(self) -> None:
        if not self._blob:
            raise ValueError("AzureBlobStorageProvider is not configured")

        await self._registry.load_from_redis()
        logger.info("ingestion_blob_run_started")
        documents = await self._blob.load_documents()
        if not documents:
            logger.warning("ingestion_blob_run_empty")
            return

        self._version_resolver.resolve(documents)
        timeout_seconds = max(1, int(self._settings.ingestion_timeout_seconds))
        await asyncio.wait_for(self._ingest_documents_concurrently(documents), timeout=timeout_seconds)

        total_records = await self._safe_vector_store_count()
        logger.info("ingestion_blob_run_completed", extra={"vector_store_records": total_records})

    async def _ingest_documents_concurrently(self, documents: List[Dict[str, Any]]) -> None:
        semaphore = asyncio.Semaphore(max(1, int(self._settings.ingestion_concurrency)))
        progress_lock = asyncio.Lock()
        progress = {
            "completed": 0,
            "indexed": 0,
            "reindexed": 0,
            "skipped": 0,
            "chunks": 0,
        }

        async def _run(index: int, doc: Dict[str, Any]) -> None:
            metadata = doc.get("metadata", {}) or {}
            source = str(metadata.get("source") or metadata.get("file_name") or f"document_{index}")
            async with semaphore:
                logger.info(
                    "ingestion_document_processing",
                    extra={"document_index": index, "document_total": len(documents), "source": source},
                )
                result = await self._process_blob_document(doc)

            async with progress_lock:
                progress["completed"] += 1
                if result["status"] == "indexed":
                    progress["indexed"] += 1
                elif result["status"] == "reindexed":
                    progress["reindexed"] += 1
                else:
                    progress["skipped"] += 1
                progress["chunks"] += int(result.get("chunks_added", 0) or 0)
                if progress["completed"] % max(1, int(self._settings.ingestion_log_interval)) == 0:
                    logger.info(
                        "ingestion_progress",
                        extra={
                            "documents_completed": progress["completed"],
                            "documents_total": len(documents),
                            "indexed": progress["indexed"],
                            "reindexed": progress["reindexed"],
                            "skipped": progress["skipped"],
                            "overall_chunk_count": progress["chunks"],
                        },
                    )

        await asyncio.gather(*(_run(index, doc) for index, doc in enumerate(documents, start=1)))
        logger.info(
            "ingestion_progress",
            extra={
                "documents_completed": progress["completed"],
                "documents_total": len(documents),
                "indexed": progress["indexed"],
                "reindexed": progress["reindexed"],
                "skipped": progress["skipped"],
                "overall_chunk_count": progress["chunks"],
            },
        )

    async def _process_blob_document(self, doc: Dict[str, Any]) -> Dict[str, Any]:
        metadata = dict(doc.get("metadata", {}) or {})
        source = str(metadata.get("source") or "unknown")
        content = doc.get("content", b"")
        return await self._ingest_document_bytes(
            source=source,
            content_bytes=content,
            metadata=metadata,
        )

    async def _ingest_document_bytes(
        self,
        *,
        source: str,
        content_bytes: bytes,
        metadata: Dict[str, Any],
        force_reindex: bool = False,
    ) -> Dict[str, Any]:
        if not content_bytes:
            logger.warning("ingestion_empty_content", extra={"source": source})
            return {"status": "skipped", "chunks_added": 0, "chunk_ids": []}

        metadata = dict(metadata or {})
        metadata["source"] = source
        metadata["file_name"] = metadata.get("file_name") or source.split("/")[-1]
        metadata["org_id"] = metadata.get("org_id") or self._extract_org_id(metadata)

        resolved_content_type = self._resolve_content_type(
            source=source,
            metadata=metadata,
            allow_extension_fallback=True,
        )
        if not resolved_content_type:
            logger.warning("ingestion_unresolved_content_type", extra={"source": source})
            return {"status": "skipped", "chunks_added": 0, "chunk_ids": []}

        parser_metadata = dict(metadata)
        parser_metadata["content_type"] = resolved_content_type

        current_hash = compute_file_hash(content_bytes)
        current_resolution_signature = self._build_resolution_signature(metadata)
        existing_entry = await self._registry.get(source)

        if existing_entry and not force_reindex:
            existing_hash = existing_entry.get("file_hash")
            existing_resolution_signature = existing_entry.get("resolution_signature")
            if existing_hash == current_hash and existing_resolution_signature == current_resolution_signature:
                logger.info("ingestion_skipped_unchanged", extra={"source": source})
                return {"status": "skipped", "chunks_added": 0, "chunk_ids": existing_entry.get("chunk_ids", []) or []}

        parsed_document = self._parser_factory.parse(content=content_bytes, metadata=parser_metadata)
        normalized_content_type = self._parser_factory._normalize_content_type(parser_metadata) or resolved_content_type
        metadata["content_type"] = normalized_content_type

        if not parsed_document.text.strip() or not parsed_document.blocks:
            logger.warning(
                "ingestion_no_structured_text",
                extra={
                    "source": source,
                    "parser_name": parsed_document.parser_name,
                    "parse_strategy": parsed_document.parse_strategy,
                },
            )
            return {"status": "skipped", "chunks_added": 0, "chunk_ids": []}

        chunk_records = self._chunker.chunk_document(parsed_document)
        if not chunk_records:
            logger.warning("ingestion_no_chunks_created", extra={"source": source})
            return {"status": "skipped", "chunks_added": 0, "chunk_ids": []}

        chunk_texts = [str(chunk["text"]) for chunk in chunk_records]
        embeddings = await self._embeddings.embed_documents(chunk_texts)
        if not embeddings or len(embeddings) != len(chunk_records):
            logger.error(
                "ingestion_embedding_mismatch",
                extra={
                    "source": source,
                    "chunk_count": len(chunk_records),
                    "embedding_count": len(embeddings) if embeddings else 0,
                },
            )
            return {"status": "skipped", "chunks_added": 0, "chunk_ids": []}

        llm_metadata = await self._metadata_extractor.extract_async(
            document_text=(parsed_document.text or "")[:2000],
            filename=str(metadata.get("file_name") or source),
        )

        doc_identifier = str(metadata.get("doc_id") or source)
        parent_doc_id = str(metadata.get("parent_doc_id") or doc_identifier)
        base_metadata = {
            **metadata,
            **llm_metadata,
            "doc_id": doc_identifier,
            "parent_doc_id": parent_doc_id,
        }

        total_chunks = len(chunk_records)
        chunk_ids = self._build_stable_chunk_ids(source, chunk_texts)
        metadatas: List[Dict[str, Any]] = []

        for index, chunk in enumerate(chunk_records):
            chunk_metadata = self._build_chunk_metadata(
                base_metadata=base_metadata,
                chunk=chunk,
                chunk_index=index,
                total_chunks=total_chunks,
                file_hash=current_hash,
            )
            validated = validate_document_metadata(chunk_metadata)
            metadatas.append(validated.model_dump())

        previous_chunk_ids = list(existing_entry.get("chunk_ids", []) or []) if existing_entry else []
        if previous_chunk_ids:
            await self._store.delete(previous_chunk_ids)
            logger.info(
                "ingestion_replacing_old_chunks",
                extra={
                    "source": source,
                    "org_id": metadata.get("org_id"),
                    "old_chunk_count": len(previous_chunk_ids),
                },
            )

        await self._store.upsert(ids=chunk_ids, embeddings=embeddings, metadatas=metadatas)

        registry_entry = {
            "file_hash": current_hash,
            "chunk_ids": chunk_ids,
            "file_name": metadata.get("file_name"),
            "folder": metadata.get("folder"),
            "content_type": metadata.get("content_type"),
            "policy_type": base_metadata.get("policy_type"),
            "country": base_metadata.get("country"),
            "department": base_metadata.get("department"),
            "region": base_metadata.get("region"),
            "org_id": metadata.get("org_id"),
            "version": base_metadata.get("version"),
            "effective_date": base_metadata.get("effective_date"),
            "document_key": base_metadata.get("document_key"),
            "document_variant_key": metadata.get("document_variant_key"),
            "is_latest": metadata.get("is_latest", True),
            "latest_version_in_family": metadata.get("latest_version_in_family"),
            "latest_effective_date_in_family": metadata.get("latest_effective_date_in_family"),
            "blob_last_modified": metadata.get("blob_last_modified"),
            "blob_etag": metadata.get("blob_etag"),
            "resolution_signature": current_resolution_signature,
            "parser_name": parsed_document.parser_name,
            "parse_strategy": parsed_document.parse_strategy,
            "structured_chunk_count": total_chunks,
        }
        await self._registry.set(source, registry_entry)

        logger.info(
            "ingestion_document_stored",
            extra={
                "source": source,
                "doc_id": doc_identifier,
                "org_id": metadata.get("org_id"),
                "chunk_count": total_chunks,
                "parser_name": parsed_document.parser_name,
                "parse_strategy": parsed_document.parse_strategy,
            },
        )
        status = "reindexed" if existing_entry else "indexed"
        return {"status": status, "chunks_added": total_chunks, "chunk_ids": chunk_ids}

    def _build_chunk_metadata(
        self,
        *,
        base_metadata: Dict[str, Any],
        chunk: Dict[str, Any],
        chunk_index: int,
        total_chunks: int,
        file_hash: str,
    ) -> Dict[str, Any]:
        metadata = {
            "text": chunk["text"],
            "source": base_metadata.get("source"),
            "doc_id": base_metadata.get("doc_id") or base_metadata.get("source"),
            "parent_doc_id": base_metadata.get("parent_doc_id") or base_metadata.get("doc_id") or base_metadata.get("source"),
            "file_name": base_metadata.get("file_name"),
            "folder": base_metadata.get("folder"),
            "content_type": base_metadata.get("content_type"),
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "policy_type": base_metadata.get("policy_type"),
            "country": base_metadata.get("country"),
            "department": base_metadata.get("department"),
            "region": base_metadata.get("region"),
            "org_id": base_metadata.get("org_id"),
            "version": base_metadata.get("version"),
            "effective_date": base_metadata.get("effective_date"),
            "document_key": base_metadata.get("document_key"),
            "document_variant_key": base_metadata.get("document_variant_key"),
            "is_latest": base_metadata.get("is_latest", True),
            "latest_version_in_family": base_metadata.get("latest_version_in_family"),
            "latest_effective_date_in_family": base_metadata.get("latest_effective_date_in_family"),
            "blob_path": base_metadata.get("blob_path"),
            "blob_last_modified": base_metadata.get("blob_last_modified"),
            "blob_etag": base_metadata.get("blob_etag"),
            "file_hash": file_hash,
            "page_number": chunk.get("page_number"),
            "section_title": chunk.get("section_title"),
            "sheet_name": chunk.get("sheet_name"),
            "row_start": chunk.get("row_start"),
            "row_end": chunk.get("row_end"),
            "content_block_type": chunk.get("block_type"),
            "parser_name": chunk.get("parser_name"),
            "parse_strategy": chunk.get("parse_strategy"),
            "chunk_strategy": chunk.get("chunk_strategy"),
            "table_context_preserved": bool(chunk.get("table_context_preserved")),
        }
        for key, value in (chunk.get("extra_metadata") or {}).items():
            metadata[key] = value
        return metadata

    def _build_stable_chunk_ids(self, source: str, chunk_texts: List[str]) -> List[str]:
        ids: List[str] = []
        seen_counts: Dict[str, int] = {}
        for chunk_text in chunk_texts:
            basis = f"{source}::{(chunk_text or '')[:120]}".encode("utf-8")
            base_id = hashlib.sha256(basis).hexdigest()[:16]
            occurrence = seen_counts.get(base_id, 0)
            seen_counts[base_id] = occurrence + 1
            ids.append(base_id if occurrence == 0 else f"{base_id}-{occurrence}")
        return ids

    async def _safe_vector_store_count(self) -> int | None:
        count_callable = getattr(self._store, "count", None)
        if not callable(count_callable):
            return None
        try:
            value = count_callable()
            if asyncio.iscoroutine(value):
                value = await value
            return int(value)
        except Exception:
            logger.exception("ingestion_vector_store_count_failed")
            return None

    def _extract_org_id(self, metadata: Dict[str, Any]) -> str | None:
        import re

        direct = metadata.get("org_id") or metadata.get("orgId") or metadata.get("organization_id")
        if isinstance(direct, str) and direct.strip():
            return direct.strip()

        blob_path = str(metadata.get("blob_path") or metadata.get("source") or "")
        if not blob_path:
            return None

        patterns = [
            r"/orgs/([^/]+)/",
            r"^orgs/([^/]+)/",
            r"/org_id=([^/]+)/",
            r"^org_id=([^/]+)/",
        ]
        normalized = f"/{blob_path.strip('/')}/"
        for pattern in patterns:
            match = re.search(pattern, normalized, flags=re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    def _build_resolution_signature(self, metadata: Dict[str, Any]) -> str:
        parts = [
            str(metadata.get("document_key") or ""),
            str(metadata.get("version") or ""),
            str(metadata.get("effective_date") or ""),
            str(metadata.get("is_latest") or False),
            str(metadata.get("latest_version_in_family") or ""),
            str(metadata.get("latest_effective_date_in_family") or ""),
        ]
        return "|".join(parts)

    def _resolve_content_type(
        self,
        *,
        source: str,
        metadata: Dict[str, Any],
        allow_extension_fallback: bool,
    ) -> str | None:
        raw = str(metadata.get("content_type") or "").strip().lower()
        if ";" in raw:
            raw = raw.split(";", 1)[0].strip()

        if raw in MIME_TO_CONTENT_TYPE:
            return MIME_TO_CONTENT_TYPE[raw]
        if raw in CONTENT_TYPE_MAP:
            return raw

        if not allow_extension_fallback:
            return None

        filename = str(metadata.get("file_name") or source or "").strip().lower()
        if "." not in filename:
            return None

        extension = filename.rsplit(".", 1)[-1]
        if extension in CONTENT_TYPE_MAP:
            return extension
        return None
