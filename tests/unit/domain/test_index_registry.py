import pytest

from app.domain.services.index_registry import IndexRegistry


class _FakeScanClient:
    def __init__(self, store: dict):
        self._store = store

    async def scan_iter(self, match: str):
        prefix = match.replace("*", "")
        for key in self._store.keys():
            if key.startswith(prefix):
                yield key


class FakeRedisClient:
    def __init__(self):
        self.store = {}
        self._client = _FakeScanClient(self.store)

    async def get_json(self, key: str):
        return self.store.get(key)

    async def set_json(self, key: str, value, ttl_seconds=None):
        self.store[key] = value
        return True

    async def delete(self, key: str):
        self.store.pop(key, None)
        return 1


@pytest.mark.asyncio
async def test_registry_survives_restart_via_redis(tmp_path):
    redis = FakeRedisClient()
    registry1 = IndexRegistry(
        registry_path=str(tmp_path / "registry1.json"),
        redis_client=redis,
    )
    await registry1.set("blob/a.pdf", {"file_hash": "abc"})

    registry2 = IndexRegistry(
        registry_path=str(tmp_path / "registry2.json"),
        redis_client=redis,
    )
    loaded = await registry2.load_from_redis()

    assert loaded == 1
    assert registry2.all()["blob/a.pdf"]["file_hash"] == "abc"


@pytest.mark.asyncio
async def test_registry_get_after_clear_reads_from_redis(tmp_path):
    redis = FakeRedisClient()
    registry = IndexRegistry(
        registry_path=str(tmp_path / "registry.json"),
        redis_client=redis,
    )
    await registry.set("blob/b.pdf", {"file_hash": "def"})

    registry.clear()
    restored = await registry.get("blob/b.pdf")

    assert restored is not None
    assert restored["file_hash"] == "def"
