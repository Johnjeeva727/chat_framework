from __future__ import annotations

import importlib

from app.core.settings import get_settings


def _reload_main(monkeypatch, *, enable_observability: str, enable_metrics: str):
    monkeypatch.setenv("ENABLE_OBSERVABILITY", enable_observability)
    monkeypatch.setenv("ENABLE_METRICS", enable_metrics)
    get_settings.cache_clear()
    import app.main as main_module

    return importlib.reload(main_module)


def test_observability_flag_controls_middleware(monkeypatch):
    main_module = _reload_main(monkeypatch, enable_observability="false", enable_metrics="false")
    middleware_names = [middleware.cls.__name__ for middleware in main_module.app.user_middleware]

    assert "RequestLoggingMiddleware" not in middleware_names
    assert "RequestContextMiddleware" not in middleware_names


def test_metrics_flag_controls_metrics_route(monkeypatch):
    main_module = _reload_main(monkeypatch, enable_observability="true", enable_metrics="true")
    route_paths = {route.path for route in main_module.app.routes}

    assert "/metrics" in route_paths
