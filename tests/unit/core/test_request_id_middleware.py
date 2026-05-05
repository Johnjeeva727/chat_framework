from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.core.logging import RequestLoggingMiddleware
from app.core.middleware import RequestContextMiddleware


def _build_app():
    app = FastAPI()
    app.add_middleware(RequestLoggingMiddleware)
    app.add_middleware(RequestContextMiddleware)

    @app.get("/ping")
    async def ping(request: Request):
        return {"request_id": request.state.request_id}

    return app


def test_request_id_uses_header_when_provided():
    client = TestClient(_build_app())
    response = client.get("/ping", headers={"X-Request-ID": "req-123"})

    assert response.status_code == 200
    assert response.json()["request_id"] == "req-123"
    assert response.headers["x-request-id"] == "req-123"


def test_request_id_is_generated_when_missing():
    client = TestClient(_build_app())
    response = client.get("/ping")

    assert response.status_code == 200
    assert response.json()["request_id"]
    assert response.headers["x-request-id"] == response.json()["request_id"]
