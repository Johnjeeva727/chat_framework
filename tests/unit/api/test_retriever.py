import json

import pytest

from app.domain.rag.query_filter_builder import QueryFilterBuilder
from app.domain.rag.rerankers.factory import RerankerFactory
from app.domain.rag.retriever import Retriever
from app.infrastructure.vector_store.base import VectorStoreResult


class FakeEmbeddings:
    async def embed_query(self, query: str):
        return [0.1, 0.2, 0.3]


class FakeStore:
    async def similarity_search(self, query_embedding, k, filters=None):
        docs = [
            VectorStoreResult(
                id="doc-1",
                score=0.95,
                metadata={"text": "India leave policy", "source": "s1", "chunk_index": 0, "fusion_score": 0.9},
            ),
            VectorStoreResult(
                id="doc-2",
                score=0.80,
                metadata={"text": "Global travel policy", "source": "s2", "chunk_index": 0, "fusion_score": 0.5},
            ),
        ]
        if filters and isinstance(filters, dict):
            return docs
        return docs

    async def fetch_all(self, filters=None, limit=500):
        return []


class FakeFilterLLM:
    async def generate_chat(self, messages, response_format=None, temperature_override=None):
        return json.dumps(
            {
                "policy_type": "leave",
                "country": "india",
                "region": None,
                "department": None,
            }
        )

    async def generate(self, prompt, **kwargs):
        return '{"score": 0.77}'


class FakeRewriteResult:
    def __init__(self, query: str):
        self.rewritten_queries = [query]


class FakeRewriter:
    async def rewrite(self, query: str, conversation_history=None):
        return FakeRewriteResult(query)


@pytest.mark.asyncio
async def test_retriever_supports_token_reranker():
    retriever = Retriever(
        embeddings=FakeEmbeddings(),
        store=FakeStore(),
        filter_builder=QueryFilterBuilder(llm=FakeFilterLLM()),
        query_rewriter=FakeRewriter(),
        reranker=RerankerFactory.create("token", llm=FakeFilterLLM()),
        enable_query_rewrite=True,
    )

    result = await retriever.retrieve("leave policy india", k=2)

    assert len(result) == 2
    assert "rerank_score" in result[0].metadata


@pytest.mark.asyncio
async def test_retriever_supports_llm_reranker():
    retriever = Retriever(
        embeddings=FakeEmbeddings(),
        store=FakeStore(),
        filter_builder=QueryFilterBuilder(llm=FakeFilterLLM()),
        query_rewriter=FakeRewriter(),
        reranker=RerankerFactory.create("llm", llm=FakeFilterLLM()),
        enable_query_rewrite=True,
    )

    result = await retriever.retrieve("leave policy india", k=2)

    assert len(result) == 2
    assert result[0].metadata.get("rerank_score") == 0.77
