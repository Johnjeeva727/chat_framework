from __future__ import annotations

import importlib

from fastapi.testclient import TestClient

from app.core.settings import get_settings


def _load_app(monkeypatch, *, environment: str, token: str | None):
    monkeypatch.setenv("ENABLE_OBSERVABILITY", "true")
    monkeypatch.setenv("ENABLE_METRICS", "true")
    monkeypatch.setenv("ENVIRONMENT", environment)
    if token is not None:
        monkeypatch.setenv("METRICS_AUTH_TOKEN", token)
    else:
        monkeypatch.delenv("METRICS_AUTH_TOKEN", raising=False)
    get_settings.cache_clear()
    import app.main as main_module

    return importlib.reload(main_module).app


def test_metrics_endpoint_allows_development_without_auth(monkeypatch):
    app = _load_app(monkeypatch, environment="development", token=None)
    client = TestClient(app)

    response = client.get("/metrics")

    assert response.status_code == 200


def test_metrics_endpoint_requires_token_outside_development(monkeypatch):
    app = _load_app(monkeypatch, environment="production", token="secret-token")
    client = TestClient(app)

    unauthorized = client.get("/metrics")
    authorized = client.get("/metrics", headers={"Authorization": "Bearer secret-token"})

    assert unauthorized.status_code == 401
    assert authorized.status_code == 200
