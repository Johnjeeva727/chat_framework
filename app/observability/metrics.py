# app/observability/metrics.py placeholder
# app/observability/metrics.py
from __future__ import annotations

import time
from collections import defaultdict
from threading import Lock
from typing import Dict, List, Optional


class _LatencyTracker:
    def __init__(self):
        self.samples: List[float] = []
        self._lock = Lock()

    def record(self, ms: float):
        with self._lock:
            self.samples.append(ms)
            if len(self.samples) > 1000:
                self.samples = self.samples[-1000:]

    def percentile(self, p: float) -> Optional[float]:
        with self._lock:
            if not self.samples:
                return None
            s = sorted(self.samples)
            return s[min(int(len(s) * p / 100), len(s) - 1)]

    def mean(self) -> Optional[float]:
        with self._lock:
            return sum(self.samples) / len(self.samples) if self.samples else None


class _Registry:
    def __init__(self):
        self._lock = Lock()
        self._counters: Dict[str, int] = defaultdict(int)
        self._latency: Dict[str, _LatencyTracker] = defaultdict(_LatencyTracker)

    def inc(self, key: str, n: int = 1):
        with self._lock:
            self._counters[key] += n

    def record_latency(self, op: str, ms: float):
        self._latency[op].record(ms)

    def snapshot(self) -> Dict:
        with self._lock:
            counters = dict(self._counters)
        latencies = {
            op: {
                "p50":  t.percentile(50),
                "p95":  t.percentile(95),
                "p99":  t.percentile(99),
                "mean": t.mean(),
            }
            for op, t in self._latency.items()
        }
        return {"counters": counters, "latencies": latencies}


_reg = _Registry()


def record_request(endpoint: str, status_code: int, latency_ms: float):
    _reg.inc("requests.total")
    _reg.inc(f"requests.status.{'2xx' if status_code < 300 else '4xx' if status_code < 500 else '5xx'}")
    _reg.record_latency("http_request", latency_ms)


def record_intent(intent: str):
    _reg.inc(f"intent.{intent.lower()}")


def record_agent(name: str, success: bool, latency_ms: float):
    _reg.inc(f"agent.{name}.total")
    _reg.inc(f"agent.{name}.{'success' if success else 'failure'}")
    _reg.record_latency(f"agent.{name}", latency_ms)


def record_tool(name: str, success: bool, latency_ms: float):
    _reg.inc(f"tool.{name}.total")
    _reg.inc(f"tool.{name}.{'success' if success else 'failure'}")
    _reg.record_latency(f"tool.{name}", latency_ms)


def record_cache_hit(hit: bool):
    _reg.inc("cache.hits" if hit else "cache.misses")


def get_metrics_snapshot() -> Dict:
    return _reg.snapshot()


class timer:
    """Use as: with timer() as t: ... then t.elapsed_ms"""
    def __enter__(self):
        self._start = time.perf_counter()
        self.elapsed_ms: float = 0.0
        return self

    def __exit__(self, *_):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000