from __future__ import annotations

import pytest

from app.metrics.cache_metrics import CacheMetricsService
from app.metrics.providers import InMemoryMetricsProvider


def test_cache_metrics_service_aggregates_hits_misses_and_savings():
    provider = InMemoryMetricsProvider()
    service = CacheMetricsService(provider)

    service.record_request()
    service.record_hit(provider="request", latency_saved_ms=120.0, tokens_saved=80.0)
    service.record_request()
    service.record_hit(provider="semantic", latency_saved_ms=300.0, tokens_saved=120.0)
    service.record_request()
    service.record_miss()

    snapshot = service.snapshot()

    assert snapshot["total_requests"] == 3
    assert snapshot["cache_hits"] == 2
    assert snapshot["cache_misses"] == 1
    assert snapshot["request_hits"] == 1
    assert snapshot["semantic_hits"] == 1
    assert snapshot["cache_hit_rate"] == pytest.approx(2 / 3)
    assert snapshot["avg_latency_saved_ms"] == pytest.approx(210.0)
    assert snapshot["total_tokens_saved"] == pytest.approx(200.0)

    provider_snapshot = provider.snapshot()
    assert provider_snapshot["gauges"]["cache_hit_rate"] == pytest.approx(2 / 3)
