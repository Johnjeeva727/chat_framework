from app.core.dependency_injection import (
    provide_chat_service,
    provide_ingestion_service,
)


def test_provide_chat_service_returns_instance():
    service = provide_chat_service()
    assert service is not None


def test_provide_ingestion_service_returns_instance():
    service = provide_ingestion_service()
    assert service is not None