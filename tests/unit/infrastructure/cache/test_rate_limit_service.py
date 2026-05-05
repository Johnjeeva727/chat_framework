import pytest

from app.infrastructure.cache.rate_limit_service import RateLimitService


@pytest.mark.asyncio
async def test_rate_limit_counter(monkeypatch):
    class FakeCache:
        def __init__(self):
            self.counts = {}

        async def increment_counter(self, key, ttl_seconds=None):
            self.counts[key] = self.counts.get(key, 0) + 1
            return self.counts[key]

    service = RateLimitService()
    service._cache = FakeCache()

    v1 = await service.increment_request_count("chat", "EMP001")
    v2 = await service.increment_request_count("chat", "EMP001")

    assert v1 == 1
    assert v2 == 2


@pytest.mark.asyncio
async def test_rate_limit_enforcement_blocks_after_limit():
    class FakeCache:
        def __init__(self):
            self.counts = {}

        async def increment_counter(self, key, ttl_seconds=None):
            self.counts[key] = self.counts.get(key, 0) + 1
            return self.counts[key]

    service = RateLimitService()
    service._cache = FakeCache()

    allowed = await service.enforce_limit(
        scope="chat:user",
        identifier="EMP001",
        limit=2,
        ttl_seconds=60,
    )
    still_allowed = await service.enforce_limit(
        scope="chat:user",
        identifier="EMP001",
        limit=2,
        ttl_seconds=60,
    )
    blocked = await service.enforce_limit(
        scope="chat:user",
        identifier="EMP001",
        limit=2,
        ttl_seconds=60,
    )

    assert allowed.allowed is True
    assert still_allowed.allowed is True
    assert blocked.allowed is False
