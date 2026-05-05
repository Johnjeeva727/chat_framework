import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.dependency_injection import provide_ingestion_service


# =====================================================
# Fake Services
# =====================================================

class FakeIngestionService:
    async def index_documents(self, docs):
        return None


class FailingIngestionService:
    async def index_documents(self, docs):
        raise Exception("Indexing failed")


# =====================================================
# Dependency Overrides
# =====================================================

def override_ingestion_service():
    return FakeIngestionService()


def override_failing_ingestion_service():
    return FailingIngestionService()


# =====================================================
# Fixtures
# =====================================================

@pytest.fixture
def client():
    # Important for upstream failure testing
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def clear_overrides():
    yield
    app.dependency_overrides.clear()


# =====================================================
# TEST CASES
# =====================================================

def test_rag_index_success(client):
    app.dependency_overrides[provide_ingestion_service] = override_ingestion_service

    payload = {
        "documents": [
            {
                "id": "doc-1",
                "text": "FastAPI is a modern web framework.",
                "metadata": {}
            },
            {
                "id": "doc-2",
                "text": "RAG systems combine retrieval and generation.",
                "metadata": {}
            }
        ]
    }

    response = client.post("/admin/rag-index", json=payload)

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "ok"
    assert data["indexed"] == 2


def test_rag_index_validation_error(client):
    payload = {
        "documents": "not-a-list"
    }

    response = client.post("/admin/rag-index", json=payload)

    assert response.status_code == 422


def test_rag_index_upstream_failure(client):
    app.dependency_overrides[provide_ingestion_service] = override_failing_ingestion_service

    payload = {
        "documents": [
            {
                "id": "doc-1",
                "text": "Test document",
                "metadata": {}
            }
        ]
    }

    response = client.post("/admin/rag-index", json=payload)

    assert response.status_code == 500

def test_rag_index_empty_list(client):
    app.dependency_overrides[provide_ingestion_service] = override_ingestion_service

    payload = {"documents": []}
    response = client.post("/admin/rag-index", json=payload)

    assert response.status_code == 200
    assert response.json()["indexed"] == 0

def test_rag_index_missing_documents(client):
    response = client.post("/admin/rag-index", json={})
    assert response.status_code == 422

def test_rag_index_missing_id(client):
    payload = {
        "documents": [
            {"text": "Sample text", "metadata": {}}
        ]
    }
    response = client.post("/admin/rag-index", json=payload)
    assert response.status_code == 422

def test_rag_index_missing_text(client):
    payload = {
        "documents": [
            {"id": "doc-1", "metadata": {}}
        ]
    }
    response = client.post("/admin/rag-index", json=payload)
    assert response.status_code == 422

def test_rag_index_metadata_default(client):
    app.dependency_overrides[provide_ingestion_service] = override_ingestion_service

    payload = {
        "documents": [
            {"id": "doc-1", "text": "Test"}
        ]
    }

    response = client.post("/admin/rag-index", json=payload)

    assert response.status_code == 200
    assert response.json()["indexed"] == 1