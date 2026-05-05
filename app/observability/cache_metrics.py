from __future__ import annotations

from collections import defaultdict
from threading import Lock
from typing import Any, Dict, Optional


class SemanticCacheMetricsRegistry:
    def __init__(self) -> None:
        self._lock = Lock()
        self._counters = defaultdict(int)
        self._scores: list[float] = []
        self._latency_improvements: list[float] = []
        self._tokens_saved: list[float] = []
        self._last_hit = False

    def record(
        self,
        *,
        event: str,
        hit: Optional[bool] = None,
        match_score: Optional[float] = None,
        latency_improvement_ms: Optional[float] = None,
        tokens_saved: Optional[float] = None,
    ) -> None:
        with self._lock:
            self._counters[event] += 1
            if hit is not None:
                self._counters[f"hit={str(bool(hit)).lower()}"] += 1
                self._last_hit = bool(hit)
            if match_score is not None:
                self._scores.append(match_score)
            if latency_improvement_ms is not None:
                self._latency_improvements.append(latency_improvement_ms)
            if tokens_saved is not None:
                self._tokens_saved.append(tokens_saved)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            counters = dict(self._counters)
            scores = list(self._scores)
            latency_improvements = list(self._latency_improvements)
            tokens_saved = list(self._tokens_saved)
            last_hit = self._last_hit

        hits = counters.get("hit", 0)
        misses = counters.get("miss", 0)
        total = hits + misses
        return {
            "counters": counters,
            "semantic_cache_hit": last_hit,
            "hit_rate": (hits / total) if total else 0.0,
            "average_match_score": (
                sum(scores) / len(scores) if scores else 0.0
            ),
            "average_latency_improvement_ms": (
                sum(latency_improvements) / len(latency_improvements)
                if latency_improvements
                else 0.0
            ),
            "average_tokens_saved": (
                sum(tokens_saved) / len(tokens_saved)
                if tokens_saved
                else 0.0
            ),
        }


_registry = SemanticCacheMetricsRegistry()


def record_semantic_cache_metric(
    *,
    event: str,
    hit: Optional[bool] = None,
    match_score: Optional[float] = None,
    latency_improvement_ms: Optional[float] = None,
    tokens_saved: Optional[float] = None,
) -> None:
    _registry.record(
        event=event,
        hit=hit,
        match_score=match_score,
        latency_improvement_ms=latency_improvement_ms,
        tokens_saved=tokens_saved,
    )


def get_semantic_cache_metrics_snapshot() -> Dict[str, Any]:
    return _registry.snapshot()
