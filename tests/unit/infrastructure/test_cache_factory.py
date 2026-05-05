from app.infrastructure.cache.cache_factory import get_cache_manager
from app.infrastructure.cache.noop_cache_manager import NoOpCacheManager
from app.infrastructure.cache.json_cache_manager import JsonCacheManager
from app.core.settings import get_settings


def test_cache_factory_returns_noop_when_disabled(monkeypatch):
    monkeypatch.setenv("CACHE_ENABLED", "false")
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("REDIS_HOST", raising=False)
    monkeypatch.delenv("REDIS_PORT", raising=False)
    monkeypatch.delenv("REDIS_PASSWORD", raising=False)
    monkeypatch.delenv("REDIS_DB", raising=False)
    monkeypatch.delenv("CACHE_TTL_SECONDS", raising=False)

    settings = get_settings()
    original_config = settings.config

    settings.config = {
        **original_config,
        "cache": {
            "enabled": False,
        },
    }

    manager = get_cache_manager()
    assert isinstance(manager, NoOpCacheManager)

    settings.config = original_config


def test_cache_factory_returns_json_cache_when_enabled(monkeypatch):
    monkeypatch.setenv("CACHE_ENABLED", "true")
    monkeypatch.setenv("REDIS_HOST", "localhost")
    monkeypatch.setenv("REDIS_PORT", "6379")
    monkeypatch.setenv("REDIS_DB", "0")
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.delenv("REDIS_PASSWORD", raising=False)
    monkeypatch.setenv("CACHE_TTL_SECONDS", "100")

    settings = get_settings()
    original_config = settings.config

    settings.config = {
        **original_config,
        "cache": {
            "enabled": True,
            "host": "localhost",
            "port": 6379,
            "db": 0,
            "ttl_seconds": 100,
        },
    }

    manager = get_cache_manager()
    assert isinstance(manager, JsonCacheManager)

    settings.config = original_config