import pytest

from app.infrastructure.cache.auth_cache import AuthCache


@pytest.mark.asyncio
async def test_auth_cache_roundtrip(monkeypatch):
    class FakeCache:
        def __init__(self):
            self.data = {}

        async def get_json(self, key):
            return self.data.get(key)

        async def set_json(self, key, value, ttl_seconds=None):
            self.data[key] = value
            return True

    auth_cache = AuthCache()
    auth_cache._cache = FakeCache()

    payload = {"keys": [{"kid": "123"}]}
    ok = await auth_cache.set_jwks("entra", payload)
    assert ok is True

    got = await auth_cache.get_jwks("entra")
    assert got == payload