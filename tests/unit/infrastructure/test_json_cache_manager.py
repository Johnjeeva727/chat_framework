import pytest

from app.infrastructure.cache.json_cache_manager import JsonCacheManager


class FakeRedisClient:
    def __init__(self):
        self.store = {}

    async def get(self, key: str):
        return self.store.get(key)

    async def set(self, key: str, value: str, ttl_seconds=None):
        self.store[key] = value
        return True

    async def delete(self, key: str):
        return 1 if self.store.pop(key, None) is not None else 0

    async def exists(self, key: str):
        return key in self.store

    async def ping(self):
        return True


@pytest.mark.asyncio
async def test_set_and_get_json():
    redis_client = FakeRedisClient()
    cache = JsonCacheManager(redis_client=redis_client, default_ttl_seconds=300)

    key = cache.build_key("rag", "policy", employee_code="E1", query="leave")

    ok = await cache.set_json(key, {"answer": "Policy response"})
    assert ok is True

    value = await cache.get_json(key)
    assert value == {"answer": "Policy response"}


@pytest.mark.asyncio
async def test_invalidate_json():
    redis_client = FakeRedisClient()
    cache = JsonCacheManager(redis_client=redis_client)

    key = "test:key"
    await cache.set_json(key, {"x": 1})

    value = await cache.get_json(key)
    assert value == {"x": 1}

    await cache.invalidate(key)

    value_after_delete = await cache.get_json(key)
    assert value_after_delete is None