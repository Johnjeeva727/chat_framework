import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.core.dependency_injection import provide_chat_service
from app.domain.services.chat_service import ChatService


class MockChatService:

    async def orchestrated_chat(self, message: str, request_id: str | None = None):
        return {
            "response": "mock response",
            "intent": "HR",
            "sub_intents": ["leave_balance"],
            "request_id": request_id
        }

    async def simple_chat(self, message: str):
        return "simple fallback response"

    async def rag_chat(self, message: str):
        class R:
            answer = "mock rag answer"
        return R()


@pytest.fixture
def client():

    def override_chat_service():
        return MockChatService()

    app.dependency_overrides[provide_chat_service] = override_chat_service

    return TestClient(app)