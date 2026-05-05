from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from threading import Lock
from typing import Any, Mapping


MetricTags = Mapping[str, Any] | None


def _normalize_tags(tags: MetricTags) -> tuple[tuple[str, str], ...]:
    if not tags:
        return ()
    return tuple(sorted((str(key), str(value)) for key, value in tags.items()))


def _metric_key(name: str, tags: MetricTags = None) -> str:
    normalized_tags = _normalize_tags(tags)
    if not normalized_tags:
        return name
    suffix = ",".join(f"{key}={value}" for key, value in normalized_tags)
    return f"{name}|{suffix}"


@dataclass
class MetricObservation:
    count: int = 0
    total: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def record(self, value: float) -> None:
        self.count += 1
        self.total += value
        self.minimum = value if self.minimum is None else min(self.minimum, value)
        self.maximum = value if self.maximum is None else max(self.maximum, value)

    def snapshot(self) -> dict[str, float | int | None]:
        mean = self.total / self.count if self.count else None
        return {
            "count": self.count,
            "sum": self.total,
            "min": self.minimum,
            "max": self.maximum,
            "mean": mean,
        }


class MetricsProvider(ABC):
    @abstractmethod
    def increment(
        self,
        name: str,
        value: int = 1,
        *,
        tags: MetricTags = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def observe(
        self,
        name: str,
        value: float,
        *,
        tags: MetricTags = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def set_gauge(
        self,
        name: str,
        value: float,
        *,
        tags: MetricTags = None,
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def snapshot(self) -> dict[str, Any]:
        raise NotImplementedError


class NoOpMetricsProvider(MetricsProvider):
    def increment(
        self,
        name: str,
        value: int = 1,
        *,
        tags: MetricTags = None,
    ) -> None:
        return None

    def observe(
        self,
        name: str,
        value: float,
        *,
        tags: MetricTags = None,
    ) -> None:
        return None

    def set_gauge(
        self,
        name: str,
        value: float,
        *,
        tags: MetricTags = None,
    ) -> None:
        return None

    def snapshot(self) -> dict[str, Any]:
        return {"counters": {}, "observations": {}, "gauges": {}}


class InMemoryMetricsProvider(MetricsProvider):
    def __init__(self) -> None:
        self._lock = Lock()
        self._counters: dict[str, int] = defaultdict(int)
        self._observations: dict[str, MetricObservation] = defaultdict(MetricObservation)
        self._gauges: dict[str, float] = {}

    def increment(
        self,
        name: str,
        value: int = 1,
        *,
        tags: MetricTags = None,
    ) -> None:
        key = _metric_key(name, tags)
        with self._lock:
            self._counters[key] += int(value)

    def observe(
        self,
        name: str,
        value: float,
        *,
        tags: MetricTags = None,
    ) -> None:
        key = _metric_key(name, tags)
        with self._lock:
            self._observations[key].record(float(value))

    def set_gauge(
        self,
        name: str,
        value: float,
        *,
        tags: MetricTags = None,
    ) -> None:
        key = _metric_key(name, tags)
        with self._lock:
            self._gauges[key] = float(value)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = dict(self._counters)
            observations = {
                key: tracker.snapshot()
                for key, tracker in self._observations.items()
            }
            gauges = dict(self._gauges)
        return {
            "counters": counters,
            "observations": observations,
            "gauges": gauges,
        }
