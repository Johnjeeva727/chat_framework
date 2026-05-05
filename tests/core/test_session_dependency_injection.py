from app.core import dependency_injection as di
from app.infrastructure.session.in_memory_session_store import InMemorySessionStore
from app.infrastructure.session.redis_session_store import RedisSessionStore


class DummySettings:
    def __init__(self, backend: str):
        self.session_store_backend = backend
        self.session_ttl_seconds = 86400


class DummyRedisClient:
    async def set_json(self, *args, **kwargs):
        return None

    async def get_json(self, *args, **kwargs):
        return None

    async def exists(self, *args, **kwargs):
        return False

    async def delete(self, *args, **kwargs):
        return None


def test_provide_session_store_returns_memory_backend(monkeypatch):
    di.provide_session_store.cache_clear()

    monkeypatch.setattr(di, "provide_settings", lambda: DummySettings("memory"))

    store = di.provide_session_store()

    assert isinstance(store, InMemorySessionStore)


def test_provide_session_store_returns_redis_backend(monkeypatch):
    di.provide_session_store.cache_clear()

    monkeypatch.setattr(di, "provide_settings", lambda: DummySettings("redis"))
    monkeypatch.setattr(di, "provide_redis_client", lambda: DummyRedisClient())

    store = di.provide_session_store()

    assert isinstance(store, RedisSessionStore)