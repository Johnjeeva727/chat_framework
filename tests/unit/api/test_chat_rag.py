import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.core.dependency_injection import provide_chat_service


# =====================================================
# Fake ChatService for RAG
# =====================================================

class FakeChatService:
    async def rag_chat(self, message: str):
        class FakeAnswer:
            answer = "Employees get 24 paid leaves per year."
        return FakeAnswer()


class FailingChatService:
    async def rag_chat(self, message: str):
        raise Exception("RAG failure")


# =====================================================
# Dependency Overrides
# =====================================================

def override_chat_service_success():
    return FakeChatService()


def override_chat_service_failure():
    return FailingChatService()


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture(autouse=True)
def clear_overrides():
    yield
    app.dependency_overrides.clear()


# =====================================================
# /chat/rag TEST CASES
# =====================================================

def test_rag_chat_success(client):
    app.dependency_overrides[provide_chat_service] = override_chat_service_success

    payload = {"message": "How many paid leaves do employees get?"}

    response = client.post("/chat/rag", json=payload)

    assert response.status_code == 200
    
    body = response.json()
    assert body["response"] == "Employees get 24 paid leaves per year."


def test_rag_chat_upstream_failure(client):
    app.dependency_overrides[provide_chat_service] = override_chat_service_failure

    payload = {"message": "How many paid leaves do employees get?"}

    response = client.post("/chat/rag", json=payload)

    assert response.status_code == 502
    assert response.json()["code"] == "UPSTREAM_ERROR"


def test_rag_chat_empty_message(client):
    response = client.post("/chat/rag", json={"message": ""})

    assert response.status_code in [400, 422]


def test_rag_chat_invalid_datatype(client):
    response = client.post("/chat/rag", json={"message": 123})

    assert response.status_code == 422


def test_rag_chat_large_input(client):
    app.dependency_overrides[provide_chat_service] = override_chat_service_success

    large_text = "Explain leave policy. " * 500

    response = client.post("/chat/rag", json={"message": large_text})

    assert response.status_code == 200
    assert "response" in response.json()
    assert isinstance(response.json()["response"], str)

def test_rag_chat_missing_message(client):
    response = client.post("/chat/rag", json={"msg": "Hello"})
    assert response.status_code == 422

def test_rag_chat_null_message(client):
    response = client.post("/chat/rag", json={"message": None})
    assert response.status_code == 422

def test_rag_chat_response_schema(client):
    app.dependency_overrides[provide_chat_service] = override_chat_service_success

    response = client.post("/chat/rag", json={"message": "Policy?"})

    body = response.json()

    assert "response" in body
    assert isinstance(body["response"], str)
    assert len(body["response"]) > 0

def test_rag_chat_whitespace_message(client):
    response = client.post("/chat/rag", json={"message": "     "})
    assert response.status_code in [400, 422]

def test_rag_chat_special_characters(client):
    app.dependency_overrides[provide_chat_service] = override_chat_service_success

    response = client.post("/chat/rag", json={"message": "@@@###$$$"})
    assert response.status_code == 200


  