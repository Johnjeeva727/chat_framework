import pytest

from app.infrastructure.cache.cache_manager import CacheManager


class FakeRedisClient:
    def __init__(self):
        self.store = {}

    async def get(self, key):
        return self.store.get(key)

    async def set(self, key, value, ttl_seconds=None):
        self.store[key] = value
        return True

    async def delete(self, key):
        return 1 if self.store.pop(key, None) is not None else 0

    async def exists(self, key):
        return key in self.store

    async def incr(self, key, ttl_seconds=None):
        self.store[key] = int(self.store.get(key, 0)) + 1
        return self.store[key]

    async def ttl(self, key):
        return 100

    async def ping(self):
        return True

    async def get_json(self, key):
        return self.store.get(key)

    async def set_json(self, key, value, ttl_seconds=None):
        self.store[key] = value
        return True

    async def close(self):
        return None


@pytest.mark.asyncio
async def test_cache_manager_get_set_json():
    cache = CacheManager(FakeRedisClient())

    ok = await cache.set_json("x", {"a": 1}, ttl_seconds=60)
    assert ok is True

    value = await cache.get_json("x")
    assert value == {"a": 1}


@pytest.mark.asyncio
async def test_cache_manager_delete():
    cache = CacheManager(FakeRedisClient())
    await cache.set_json("x", {"a": 1})
    deleted = await cache.delete("x")
    assert deleted == 1


@pytest.mark.asyncio
async def test_cache_manager_counter():
    cache = CacheManager(FakeRedisClient())
    v1 = await cache.increment_counter("rate:chat:EMP001", ttl_seconds=60)
    v2 = await cache.increment_counter("rate:chat:EMP001", ttl_seconds=60)
    assert v1 == 1
    assert v2 == 2