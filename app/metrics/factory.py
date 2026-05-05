from __future__ import annotations

from functools import lru_cache

from app.core.settings import get_settings
from app.metrics.providers import InMemoryMetricsProvider, MetricsProvider, NoOpMetricsProvider


@lru_cache
def get_metrics_provider() -> MetricsProvider:
    settings = get_settings()
    metrics_cfg = settings.config.get("metrics", {}) if isinstance(settings.config, dict) else {}
    enabled = bool(
        metrics_cfg.get(
            "enabled",
            bool(getattr(settings, "enable_metrics", False) or getattr(settings, "metrics_enabled", False)),
        )
    )
    if not enabled:
        return NoOpMetricsProvider()

    provider_name = str(
        getattr(settings, "metrics_provider", None)
        or metrics_cfg.get("provider")
        or "in_memory"
    ).strip().lower()

    if provider_name == "in_memory":
        return InMemoryMetricsProvider()

    return InMemoryMetricsProvider()
