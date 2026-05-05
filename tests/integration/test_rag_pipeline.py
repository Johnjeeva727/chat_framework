import pytest

from app.domain.rag.chunking_strategy import ChunkingStrategy
from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.domain.rag.query_filter_builder import QueryFilterBuilder
from app.domain.rag.rerankers.factory import RerankerFactory
from app.domain.rag.retriever import Retriever
from app.infrastructure.vector_store.base import VectorStoreResult


class FakeEmbeddings:
    async def embed_query(self, query: str):
        return [0.1, 0.2]


class OrgAwareStore:
    def __init__(self):
        self.docs = [
            VectorStoreResult(
                id="a-1",
                score=0.9,
                metadata={"text": "Org A leave policy", "org_id": "org_a", "source": "a", "chunk_index": 0},
            ),
            VectorStoreResult(
                id="b-1",
                score=0.88,
                metadata={"text": "Org B leave policy", "org_id": "org_b", "source": "b", "chunk_index": 0},
            ),
        ]

    async def similarity_search(self, query_embedding, k, filters=None):
        if not filters:
            return self.docs
        org_filter = filters.get("org_id")
        if isinstance(org_filter, str):
            return [doc for doc in self.docs if doc.metadata.get("org_id") == org_filter]
        return self.docs

    async def fetch_all(self, filters=None, limit=500):
        return []


@pytest.mark.asyncio
async def test_org_scoped_retrieval_never_returns_other_org_docs():
    retriever = Retriever(
        embeddings=FakeEmbeddings(),
        store=OrgAwareStore(),
        filter_builder=QueryFilterBuilder(llm=None),
        query_rewriter=None,
        keyword_retriever=None,
        reranker=RerankerFactory.create("token", llm=None),
        enable_query_rewrite=False,
    )

    docs_for_org_b = await retriever.retrieve(
        query="leave policy",
        k=5,
        filters={"org_id": "org_b"},
    )

    assert docs_for_org_b
    assert all(doc.metadata.get("org_id") == "org_b" for doc in docs_for_org_b)


def test_table_chunking_preserves_table_context_when_table_fits():
    table_text = "\n".join(
        [
            "Sheet: Benefit Matrix",
            "Headers: Tenure Band | Leave Days | Allowance",
            "Row 1: Tenure Band: 0-6 months; Leave Days: 5; Allowance: 2000; range_label: 0 to 6 months",
            "Row 2: Tenure Band: 6-12 months; Leave Days: 8; Allowance: 3000; range_label: 6 to 12 months",
            "Row 3: Tenure Band: 12-24 months; Leave Days: 12; Allowance: 4000; range_label: 12 to 24 months",
            "Row 4: Tenure Band: 24-36 months; Leave Days: 15; Allowance: 5000; range_label: 24 to 36 months",
            "Row 5: Tenure Band: >36 months; Leave Days: 18; Allowance: 6000; range_label: greater than 36 months",
        ]
    )
    parsed = ParsedDocument(
        text=table_text,
        blocks=[ParsedBlock(text=table_text, block_type="table", sheet_name="Benefit Matrix")],
        parser_name="XLSXParser",
        parse_strategy="table_grouped",
    )

    chunker = ChunkingStrategy(max_chars=1400, overlap_chars=200, min_chunk_chars=300)
    chunks = chunker.chunk_document(parsed)

    assert len(chunks) == 1
    assert chunks[0]["table_context_preserved"] is True
    assert "24-36 months" in chunks[0]["text"]
