from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from app.domain.rag.models import RetrievedDocument

class Reranker(ABC):
    @abstractmethod
    async def rerank(
        self,
        query: str,
        docs: List[RetrievedDocument],
        top_k: int,
    ) -> List[RetrievedDocument]:
        raise NotImplementedError
