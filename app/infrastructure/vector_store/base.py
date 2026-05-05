from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


@dataclass
class VectorStoreResult:
    id: str
    score: float
    metadata: Dict[str, Any]
    text: str = ""


class BaseVectorStore(ABC):
    @abstractmethod
    async def upsert(
        self,
        ids: Sequence[str],
        embeddings: Sequence[List[float]],
        metadatas: Sequence[Dict[str, Any]],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    async def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[VectorStoreResult]:
        raise NotImplementedError

    @abstractmethod
    async def delete(self, ids: Sequence[str]) -> None:
        raise NotImplementedError

    @abstractmethod
    async def fetch_all(
        self,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 500,
    ) -> List[VectorStoreResult]:
        """
        Fetch stored chunks for lexical retrieval / reranking support.
        """
        raise NotImplementedError
