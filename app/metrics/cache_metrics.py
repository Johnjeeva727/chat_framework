from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any

from app.metrics.providers import MetricsProvider, NoOpMetricsProvider


@dataclass(frozen=True)
class CacheMetricsSnapshot:
    total_requests: int
    cache_hits: int
    cache_misses: int
    semantic_hits: int
    request_hits: int
    cache_hit_rate: float
    avg_latency_saved_ms: float
    total_tokens_saved: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "semantic_hits": self.semantic_hits,
            "request_hits": self.request_hits,
            "cache_hit_rate": self.cache_hit_rate,
            "avg_latency_saved_ms": self.avg_latency_saved_ms,
            "total_tokens_saved": self.total_tokens_saved,
        }


class CacheMetricsService:
    def __init__(self, metrics_provider: MetricsProvider | None = None) -> None:
        self._metrics = metrics_provider or NoOpMetricsProvider()
        self._lock = Lock()
        self._total_requests = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._semantic_hits = 0
        self._request_hits = 0
        self._total_latency_saved_ms = 0.0
        self._total_tokens_saved = 0.0

    def record_request(self) -> None:
        with self._lock:
            self._total_requests += 1
            snapshot = self._snapshot_locked()
        self._metrics.increment("cache_total_requests")
        self._emit_gauges(snapshot)

    def record_hit(
        self,
        *,
        provider: str,
        latency_saved_ms: float = 0.0,
        tokens_saved: float = 0.0,
    ) -> None:
        normalized_provider = str(provider or "unknown").strip().lower()
        with self._lock:
            self._cache_hits += 1
            if normalized_provider == "semantic":
                self._semantic_hits += 1
            elif normalized_provider == "request":
                self._request_hits += 1
            self._total_latency_saved_ms += max(0.0, float(latency_saved_ms or 0.0))
            self._total_tokens_saved += max(0.0, float(tokens_saved or 0.0))
            snapshot = self._snapshot_locked()

        self._metrics.increment("cache_hits_total")
        self._metrics.increment(
            "cache_provider_hits_total",
            tags={"provider": normalized_provider},
        )
        if latency_saved_ms > 0.0:
            self._metrics.observe(
                "cache_latency_saved_ms",
                float(latency_saved_ms),
                tags={"provider": normalized_provider},
            )
        if tokens_saved > 0.0:
            self._metrics.observe(
                "cache_tokens_saved",
                float(tokens_saved),
                tags={"provider": normalized_provider},
            )
        self._emit_gauges(snapshot)

    def record_miss(self) -> None:
        with self._lock:
            self._cache_misses += 1
            snapshot = self._snapshot_locked()
        self._metrics.increment("cache_misses_total")
        self._emit_gauges(snapshot)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            snapshot = self._snapshot_locked()
        return snapshot.to_dict()

    def _snapshot_locked(self) -> CacheMetricsSnapshot:
        hit_rate = (
            self._cache_hits / self._total_requests
            if self._total_requests
            else 0.0
        )
        average_latency_saved_ms = (
            self._total_latency_saved_ms / self._cache_hits
            if self._cache_hits
            else 0.0
        )
        return CacheMetricsSnapshot(
            total_requests=self._total_requests,
            cache_hits=self._cache_hits,
            cache_misses=self._cache_misses,
            semantic_hits=self._semantic_hits,
            request_hits=self._request_hits,
            cache_hit_rate=hit_rate,
            avg_latency_saved_ms=average_latency_saved_ms,
            total_tokens_saved=self._total_tokens_saved,
        )

    def _emit_gauges(self, snapshot: CacheMetricsSnapshot) -> None:
        self._metrics.set_gauge("cache_hit_rate", snapshot.cache_hit_rate)
        self._metrics.set_gauge("cache_total_requests_gauge", float(snapshot.total_requests))
        self._metrics.set_gauge("cache_hits_gauge", float(snapshot.cache_hits))
        self._metrics.set_gauge("cache_misses_gauge", float(snapshot.cache_misses))
        self._metrics.set_gauge("cache_semantic_hits_gauge", float(snapshot.semantic_hits))
        self._metrics.set_gauge("cache_request_hits_gauge", float(snapshot.request_hits))
        self._metrics.set_gauge("cache_avg_latency_saved_ms", snapshot.avg_latency_saved_ms)
        self._metrics.set_gauge("cache_total_tokens_saved", snapshot.total_tokens_saved)
