from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

import chromadb

from app.infrastructure.vector_store.base import BaseVectorStore, VectorStoreResult

logger = logging.getLogger(__name__)


class ChromaDBVectorStore(BaseVectorStore):
    def __init__(
        self,
        host: str = "localhost",
        port: int = 8000,
        collection_name: str = "enterprise_policy_docs",
    ) -> None:
        self.host = host
        self.port = port
        self.collection_name = collection_name

        try:
            self._client = chromadb.HttpClient(host=self.host, port=self.port)
            self._client.heartbeat()

            self._collection = self._client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "Enterprise chatbot policy knowledge base"},
            )

            logger.info(
                "[ChromaDBVectorStore] Initialized host=%s port=%s collection=%s",
                self.host,
                self.port,
                self.collection_name,
            )
        except Exception as e:
            logger.exception(
                "[ChromaDBVectorStore] Failed to connect to Chroma host=%s port=%s",
                self.host,
                self.port,
            )
            raise RuntimeError(
                f"ChromaDB is configured but not reachable at {self.host}:{self.port}. "
                "Start the Chroma server first, then restart FastAPI."
            ) from e

    async def upsert(
        self,
        ids: Sequence[str],
        embeddings: Sequence[List[float]],
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(embeddings) == len(metadatas)):
            raise ValueError("ids, embeddings, and metadatas must be the same length")

        if not ids:
            logger.warning("[ChromaDBVectorStore] No ids provided for upsert")
            return

        documents: List[str] = []
        safe_metadatas: List[Dict[str, Any]] = []

        for meta in metadatas:
            safe_meta = dict(meta or {})
            text = safe_meta.get("text") or safe_meta.get("content") or ""
            documents.append(text)
            safe_meta["text"] = text
            safe_metadatas.append(safe_meta)

        self._collection.upsert(
            ids=list(ids),
            embeddings=[list(e) for e in embeddings],
            metadatas=safe_metadatas,
            documents=documents,
        )

        logger.info(
            "[ChromaDBVectorStore] Upserted %s vectors into collection=%s",
            len(ids),
            self.collection_name,
        )

    async def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[VectorStoreResult]:
        if not query_embedding:
            logger.warning("[ChromaDBVectorStore] Empty query embedding")
            return []

        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": k,
        }
        if filters:
            kwargs["where"] = self._build_where_clause(filters)

        try:
            logger.info(
                "[ChromaDBVectorStore] Querying collection=%s k=%s filters=%s",
                self.collection_name,
                k,
                filters,
            )
            result = self._collection.query(**kwargs)
        except Exception:
            logger.exception("[ChromaDBVectorStore] Query failed")
            return []

        ids = (result.get("ids") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]

        response: List[VectorStoreResult] = []
        for idx, doc_id in enumerate(ids):
            meta = dict(metadatas[idx] or {}) if idx < len(metadatas) else {}
            if idx < len(documents) and documents[idx] and "text" not in meta:
                meta["text"] = documents[idx]

            distance = float(distances[idx]) if idx < len(distances) else 1.0
            # Chroma returns distances, which can exceed 1.0 depending on metric/config.
            # Convert to a bounded similarity score instead of clipping most matches to 0.
            score = 1.0 / (1.0 + max(distance, 0.0))
            meta["_distance"] = distance
            meta["_semantic_score"] = score
            meta["_relevance_score"] = score

            response.append(
                VectorStoreResult(
                    id=doc_id,
                    score=score,
                    metadata=meta,
                    text=str(meta.get("text") or ""),
                )
            )

        response.sort(key=lambda x: x.score, reverse=True)
        return response

    async def fetch_all(
        self,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 500,
    ) -> List[VectorStoreResult]:
        try:
            logger.info(
                "[ChromaDBVectorStore] Fetching chunks collection=%s limit=%s filters=%s",
                self.collection_name,
                limit,
                filters,
            )

            kwargs: Dict[str, Any] = {
                "include": ["metadatas", "documents"],
                "limit": limit,
            }
            if filters:
                kwargs["where"] = self._build_where_clause(filters)

            result = self._collection.get(**kwargs)
        except Exception:
            logger.exception("[ChromaDBVectorStore] Fetch_all failed")
            return []

        ids = result.get("ids", []) or []
        metadatas = result.get("metadatas", []) or []
        documents = result.get("documents", []) or []

        rows: List[VectorStoreResult] = []
        for idx, doc_id in enumerate(ids):
            meta = dict(metadatas[idx] or {}) if idx < len(metadatas) else {}
            if idx < len(documents) and documents[idx] and "text" not in meta:
                meta["text"] = documents[idx]

            rows.append(
                VectorStoreResult(
                    id=doc_id,
                    score=0.0,
                    metadata=meta,
                    text=str(meta.get("text") or ""),
                )
            )

        return rows

    def _build_where_clause(self, filters: Dict[str, Any]) -> Dict[str, Any]:
        normalized = [
            {key: value}
            for key, value in (filters or {}).items()
            if value is not None and value != ""
        ]
        if not normalized:
            return {}
        if len(normalized) == 1:
            return normalized[0]
        return {"$and": normalized}

    async def delete(self, ids: Sequence[str]) -> None:
        if not ids:
            logger.warning("[ChromaDBVectorStore] No ids provided for delete")
            return

        self._collection.delete(ids=list(ids))
        logger.info("[ChromaDBVectorStore] Deleted %s vectors", len(ids))

    async def count(self) -> int:
        try:
            data = self._collection.get()
            total = len(data.get("ids", []))
            logger.info(
                "[ChromaDBVectorStore] Collection=%s current record count=%s",
                self.collection_name,
                total,
            )
            return total
        except Exception:
            logger.exception("[ChromaDBVectorStore] Count failed")
            return 0
