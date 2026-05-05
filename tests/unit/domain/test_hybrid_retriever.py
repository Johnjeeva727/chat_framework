import pytest

import app.infrastructure.vector_store.hybrid_retriever as hybrid_module
from app.infrastructure.vector_store.hybrid_retriever import HybridRetriever
from app.infrastructure.vector_store.in_memory import InMemoryVectorStore


@pytest.mark.asyncio
async def test_hybrid_keyword_search_uses_filename_metadata_for_short_queries():
    store = InMemoryVectorStore()
    await store.upsert(
        ids=["wss-doc", "insurance-doc"],
        embeddings=[[1.0, 0.0], [1.0, 0.0]],
        metadatas=[
            {
                "text": "Application steps and approval flow for employee remote work requests.",
                "file_name": "WSS_User_Manual.pdf",
                "blob_path": "Leave/WSS_User_Manual.pdf",
            },
            {
                "text": "Insurance enrollment and beneficiary coverage details.",
                "file_name": "Employee_Insurance_Plan.pdf",
                "blob_path": "Compensation & Benefits/Employee_Insurance_Plan.pdf",
            },
        ],
    )
    retriever = HybridRetriever(vector_store=store)

    results = await retriever._naive_keyword_search("WSS", filters=None, k=2)

    assert results
    assert results[0].id == "wss-doc"


@pytest.mark.asyncio
async def test_hybrid_bm25_rebuilds_for_changed_corpus(monkeypatch):
    class FakeBM25:
        def __init__(self, corpus_tokens):
            self._corpus_tokens = corpus_tokens

        def get_scores(self, query_tokens):
            query_set = set(query_tokens)
            return [float(len(query_set & set(doc_tokens))) for doc_tokens in self._corpus_tokens]

    monkeypatch.setattr(hybrid_module, "BM25Okapi", FakeBM25)

    store = InMemoryVectorStore()
    await store.upsert(
        ids=["leave-doc", "leave-guide", "wss-doc", "wss-faq"],
        embeddings=[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        metadatas=[
            {"text": "Annual leave carry forward rules", "file_name": "Carryforward_Handbook.pdf", "policy_type": "leave"},
            {"text": "Leave encashment and annual carry forward guide", "file_name": "Encashment_Guide.pdf", "policy_type": "leave"},
            {"text": "Application steps and approval flow", "file_name": "WSS_User_Manual.pdf", "policy_type": "wss"},
            {"text": "Frequently asked questions for workspace self service", "file_name": "WSS_FAQ.pdf", "policy_type": "wss"},
        ],
    )
    retriever = HybridRetriever(vector_store=store)

    leave_results = await retriever._keyword_search("handbook", filters={"policy_type": "leave"}, k=1)
    wss_results = await retriever._keyword_search("manual", filters={"policy_type": "wss"}, k=1)

    assert leave_results[0].id == "leave-doc"
    assert wss_results[0].id == "wss-doc"
