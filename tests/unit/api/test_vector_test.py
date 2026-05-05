import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.infrastructure.embeddings.embedding_factory import get_embeddings
from app.infrastructure.vector_store.vector_store_factory import get_vector_store


# =====================================================
# Fake Embeddings
# =====================================================

class FakeEmbeddings:
    async def embed_documents(self, docs):
        # Return fixed-size fake embeddings
        return [[0.1, 0.2, 0.3] for _ in docs]

    async def embed_query(self, query):
        return [0.1, 0.2, 0.3]


# =====================================================
# Fake Vector Store
# =====================================================

class FakeVectorStoreResult:
    def __init__(self, id, score, metadata):
        self.id = id
        self.score = score
        self.metadata = metadata


class FakeVectorStore:
    async def upsert(self, ids, embeddings, metadatas):
        # No-op for test
        return None

    async def similarity_search(self, query_embedding, k):
        return [
            FakeVectorStoreResult(
                id="doc-2",
                score=0.95,
                metadata={"text": "Azure OpenAI provides powerful LLM capabilities."},
            ),
            FakeVectorStoreResult(
                id="doc-1",
                score=0.75,
                metadata={"text": "I love working with enterprise chatbots."},
            ),
            FakeVectorStoreResult(
                id="doc-0",
                score=0.50,
                metadata={"text": "Pizza is my favourite food."},
            ),
        ]
    
# =====================================================
# Fake Vector Store (Failure Case)
# =====================================================

class FailingVectorStore:
    async def upsert(self, ids, embeddings, metadatas):
        raise Exception("Vector store failure")

    async def similarity_search(self, query_embedding, k):
        raise Exception("Vector search failure")


def override_failing_vector_store():
    return FailingVectorStore()


# =====================================================
# Dependency Overrides
# =====================================================

def override_embeddings():
    return FakeEmbeddings()


def override_vector_store():
    return FakeVectorStore()


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)

@pytest.fixture(autouse=True)
def clear_overrides():
    yield
    app.dependency_overrides.clear()


# =====================================================
# TEST CASES: /admin/vector-test
# =====================================================

def test_vector_test_success(client):
    app.dependency_overrides[get_embeddings] = override_embeddings
    app.dependency_overrides[get_vector_store] = override_vector_store

    payload = {
        "documents": [
            "Pizza is my favourite food.",
            "I love working with enterprise chatbots.",
            "Azure OpenAI provides powerful LLM capabilities.",
        ],
        "query": "Which text talks about large language models?",
    }

    response = client.post("/admin/vector-test", json=payload)

    assert response.status_code == 200
    data = response.json()

    assert "results" in data
    assert len(data["results"]) == 3
    assert data["results"][0]["id"] == "doc-2"
    assert isinstance(data["results"][0]["score"], float)

def test_vector_test_upstream_failure(client):
    app.dependency_overrides[get_embeddings] = override_embeddings
    app.dependency_overrides[get_vector_store] = override_failing_vector_store

    payload = {
        "documents": [
            "Test document 1",
            "Test document 2"
        ],
        "query": "Test query",
    }

    response = client.post("/admin/vector-test", json=payload)

    assert response.status_code == 500

def test_vector_test_invalid_datatype(client):
    payload = {
        "documents": "not-a-list",
        "query": 123,
    }

    response = client.post("/admin/vector-test", json=payload)

    assert response.status_code == 422

def test_vector_test_empty_documents(client):
    app.dependency_overrides[get_embeddings] = override_embeddings
    app.dependency_overrides[get_vector_store] = override_vector_store

    payload = {
        "documents": [],
        "query": "test"
    }

    response = client.post("/admin/vector-test", json=payload)
    assert response.status_code == 200

def test_vector_test_missing_query(client):
    payload = {
        "documents": ["doc1"]
    }
    response = client.post("/admin/vector-test", json=payload)
    assert response.status_code == 422

def test_vector_test_null_query(client):
    payload = {
        "documents": ["doc1"],
        "query": None
    }
    response = client.post("/admin/vector-test", json=payload)
    assert response.status_code == 422

def test_vector_test_large_document_list(client):
    app.dependency_overrides[get_embeddings] = override_embeddings
    app.dependency_overrides[get_vector_store] = override_vector_store

    payload = {
        "documents": ["Doc"] * 100,
        "query": "Test"
    }

    response = client.post("/admin/vector-test", json=payload)
    assert response.status_code == 200

def test_vector_test_response_schema(client):
    app.dependency_overrides[get_embeddings] = override_embeddings
    app.dependency_overrides[get_vector_store] = override_vector_store

    payload = {
        "documents": ["Doc1"],
        "query": "Test"
    }

    response = client.post("/admin/vector-test", json=payload)

    body = response.json()

    assert "results" in body
    assert isinstance(body["results"], list)