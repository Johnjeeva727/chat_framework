import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.dependency_injection import provide_chat_service


# =====================================================
# Fake Services (Only for /chat -> simple_chat)
# =====================================================

class FakeChatService:
    async def simple_chat(self, message: str):
        return "Mocked AI response"


class FailingChatService:
    async def simple_chat(self, message: str):
        raise Exception("LLM failure")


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
# /chat Tests
# =====================================================

def test_chat_success(client): 

    app.dependency_overrides[provide_chat_service] = override_chat_service_success 

    response = client.post("/chat", json={"message": "Hello"}) 

    assert response.status_code == 200 

    body = response.json() 

    assert body["response"] == "Mocked AI response"


def test_chat_upstream_failure(client):
    app.dependency_overrides[provide_chat_service] = override_chat_service_failure

    response = client.post("/chat", json={"message": "Hello"})

    assert response.status_code == 502
    assert response.json()["code"] == "UPSTREAM_ERROR"


def test_chat_validation_error(client):
    response = client.post("/chat", json={})
    assert response.status_code == 422

def test_chat_empty_message(client):
    response = client.post("/chat", json={"message": ""})
    assert response.status_code == 422

def test_chat_large_input(client):
    large_text = "A" * 5000

    response = client.post(
        "/chat",
        json={"message": large_text}
    )

    assert response.status_code in [200, 502]

def test_chat_response_schema(client):
    app.dependency_overrides[provide_chat_service] = override_chat_service_success

    response = client.post("/chat", json={"message": "Hello"})

    body = response.json()

    assert "response" in body
    assert isinstance(body["response"], str)

def test_chat_missing_message_key(client):
    response = client.post("/chat", json={"msg": "Hello"})
    assert response.status_code == 422

def test_chat_null_message(client):
    response = client.post("/chat", json={"message": None})
    assert response.status_code == 422

def test_chat_response_type_is_string(client):
    app.dependency_overrides[provide_chat_service] = override_chat_service_success

    response = client.post("/chat", json={"message": "Test"})

    assert response.status_code == 200
    assert type(response.json()["response"]) is str


#phase 3 - test cases

def test_chat_success_phase3(client):
    response = client.post("/chat", json={"message": "How many leaves do I have?"})

    assert response.status_code == 200

    body = response.json()

    assert "response" in body


def test_chat_contains_intent_metadata(client):
    response = client.post("/chat", json={"message": "Leave balance"})

    body = response.json()

    assert "debug" in body
    assert "intents" in body["debug"]
    assert isinstance(body["debug"]["intents"], list)
    assert "HR" in body["debug"]["intents"]


def test_chat_contains_sub_intents(client):
    response = client.post("/chat", json={"message": "Leave balance and raise ticket"})

    body = response.json()

    assert "debug" in body
    assert "sub_intents" in body["debug"]
    assert isinstance(body["debug"]["sub_intents"], dict)
    assert "HR" in body["debug"]["sub_intents"]
    assert "LEAVE_BALANCE" in body["debug"]["sub_intents"]["HR"]

def test_chat_long_message(client):

    msg = "leave " * 200

    response = client.post("/chat", json={"message": msg})

    assert response.status_code == 200

def test_chat_special_characters(client):
    response = client.post("/chat", json={"message": "@#$ leave ???"})

    assert response.status_code == 200

def test_chat_multiple_intents(client):
    response = client.post(
        "/chat",
        json={"message": "Check leave balance and reset laptop password"}
    )

    assert response.status_code == 200


def test_chat_missing_message_field(client):
    response = client.post("/chat", json={})

    assert response.status_code == 422


def test_chat_null_message_phase3(client):
    response = client.post("/chat", json={"message": None})

    assert response.status_code == 422