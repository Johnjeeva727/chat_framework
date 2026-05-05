from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.infrastructure.vector_store.base import BaseVectorStore, VectorStoreResult

logger = logging.getLogger(__name__)


class InMemoryVectorStore(BaseVectorStore):
    """
    In-memory vector store using cosine similarity.

    Suitable for local testing and unit tests, with a few useful additions:
    - score threshold filtering
    - metadata safety handling
    - debug logging
    """

    def __init__(self) -> None:
        # id -> (embedding, metadata)
        self._store: Dict[str, Tuple[List[float], Dict[str, Any]]] = {}

    async def upsert(
        self,
        ids: Sequence[str],
        embeddings: Sequence[List[float]],
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(embeddings) == len(metadatas)):
            raise ValueError("ids, embeddings, and metadatas must be the same length")

        inserted = 0

        for _id, emb, meta in zip(ids, embeddings, metadatas):
            if not emb:
                logger.warning("[VectorStore] Skipping empty embedding for %s", _id)
                continue

            safe_meta = dict(meta or {})

            # Ensure retrievable text exists in metadata
            if "text" not in safe_meta:
                safe_meta["text"] = safe_meta.get("content", "")

            self._store[_id] = (emb, safe_meta)
            inserted += 1

        logger.info("[VectorStore] Upserted %s vectors", inserted)

    async def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        score_threshold: float = 0.5,
    ) -> List[VectorStoreResult]:
        if not query_embedding:
            logger.warning("[VectorStore] Empty query embedding")
            return []

        if not self._store:
            logger.warning("[VectorStore] Store is empty")
            return []

        results: List[VectorStoreResult] = []

        for _id, (emb, meta) in self._store.items():
            if filters and not self._matches_filters(meta, filters):
                continue

            score = self._cosine_similarity(query_embedding, emb)

            if score < score_threshold:
                continue

            results.append(
                VectorStoreResult(
                    id=_id,
                    score=score,
                    metadata=meta,
                    text=str(meta.get("text") or ""),
                )
            )

        if not results:
            logger.info("[VectorStore] No results above threshold")
            return []

        results.sort(key=lambda r: r.score, reverse=True)
        top_k = results[:k]

        logger.info("[VectorStore] Returning %s results", len(top_k))
        return top_k

    async def delete(self, ids: Sequence[str]) -> None:
        deleted = 0

        for _id in ids:
            if _id in self._store:
                del self._store[_id]
                deleted += 1

        logger.info("[VectorStore] Deleted %s vectors", deleted)

    async def fetch_all(
        self,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 500,
    ) -> List[VectorStoreResult]:
        rows: List[VectorStoreResult] = []
        for _id, (_emb, meta) in self._store.items():
            if filters and not self._matches_filters(meta, filters):
                continue
            rows.append(
                VectorStoreResult(
                    id=_id,
                    score=0.0,
                    metadata=dict(meta),
                    text=str(meta.get("text") or ""),
                )
            )
        return rows[:limit]

    @staticmethod
    def _cosine_similarity(a: List[float], b: List[float]) -> float:
        if len(a) != len(b):
            return 0.0

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot / (norm_a * norm_b)

    @staticmethod
    def _matches_filters(
        metadata: Dict[str, Any],
        filters: Dict[str, Any],
    ) -> bool:
        for key, value in filters.items():
            if metadata.get(key) != value:
                return False
        return True

    def count(self) -> int:
        size = len(self._store)
        logger.info("[VectorStore] Total vectors: %s", size)
        return size

    def clear(self) -> None:
        self._store.clear()
        logger.info("[VectorStore] Cleared all vectors")
