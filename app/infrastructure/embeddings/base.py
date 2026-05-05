# app/infrastructure/embeddings/base.py placeholder
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Sequence


class BaseEmbeddings(ABC):
    """
    Abstract interface for embeddings providers.

    Implementations can be backed by:
    - Azure OpenAI
    - OpenAI
    - AWS Bedrock
    - Local models
    """

    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """Embed a single text string into a vector."""
        raise NotImplementedError

    @abstractmethod
    async def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a list of documents into vectors."""
        raise NotImplementedError

    @abstractmethod
    async def embed_query(self, text: str) -> List[float]:
        """
        Embed a query string.

        Often same as embed_text, but kept separate for future
        weighting or query-specific techniques.
        """
        raise NotImplementedError