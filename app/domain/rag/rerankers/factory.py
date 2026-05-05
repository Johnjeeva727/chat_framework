from __future__ import annotations

from app.domain.rag.reranker import Reranker
from app.domain.rag.rerankers.llm_reranker import LLMReranker
from app.domain.rag.rerankers.token_reranker import TokenReranker
from app.infrastructure.llm.base import BaseLLM


class RerankerFactory:
    @staticmethod
    def create(reranker_type: str, llm: BaseLLM | None) -> Reranker:
        normalized = (reranker_type or "").strip().lower()
        if normalized == "llm":
            return LLMReranker(llm=llm)
        if normalized == "token":
            return TokenReranker()
        return TokenReranker()
