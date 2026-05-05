from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code in {200, 503}
    body = response.json()
    assert body["status"] in {"ok", "degraded", "unhealthy"}
    assert "components" in body
    assert "vector_store" in body["components"]
    assert "redis" in body["components"]
    assert "blob_storage" in body["components"]
    assert "external_api_configured" in body

def test_health_wrong_method():
    response = client.post("/health")
    assert response.status_code == 405
