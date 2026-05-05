from __future__ import annotations

import asyncio
import logging
from contextlib import suppress
from dataclasses import dataclass
from typing import Optional

from app.domain.services.ingestion_service import IngestionService

logger = logging.getLogger(__name__)


@dataclass
class AutoIndexStats:
    cycles_run: int = 0
    last_status: str = "never_started"
    last_error: str | None = None


class AutoIndexService:
    """
    Step 9:
    Background auto-indexing service.

    It periodically polls Azure Blob Storage and asks IngestionService
    to perform one incremental synchronization cycle.
    """

    def __init__(
        self,
        ingestion_service: IngestionService,
        interval_seconds: int = 300,
        enabled: bool = True,
    ) -> None:
        self._ingestion_service = ingestion_service
        self._interval_seconds = max(30, interval_seconds)
        self._enabled = enabled
        self._task: Optional[asyncio.Task] = None
        self._running = False
        self._stats = AutoIndexStats()

    @property
    def stats(self) -> AutoIndexStats:
        return self._stats

    async def start(self) -> None:
        if not self._enabled:
            logger.info("[AutoIndexService] Disabled. Background sync will not start.")
            return

        if self._task and not self._task.done():
            logger.info("[AutoIndexService] Already running.")
            return

        logger.info(
            "[AutoIndexService] Starting background sync interval=%s seconds",
            self._interval_seconds,
        )
        try:
            loaded = await self._ingestion_service._registry.load_from_redis()  # noqa: SLF001
            logger.info("[AutoIndexService] Preloaded index registry entries from redis=%s", loaded)
        except Exception:
            logger.exception("[AutoIndexService] Failed preloading index registry from redis")
        self._running = True
        self._task = asyncio.create_task(self._run_loop(), name="auto-index-service")

    async def stop(self) -> None:
        if not self._task:
            return

        logger.info("[AutoIndexService] Stopping background sync...")
        self._running = False
        self._task.cancel()

        with suppress(asyncio.CancelledError):
            await self._task

        self._task = None
        logger.info("[AutoIndexService] Background sync stopped.")

    async def run_once(self) -> None:
        """
        Useful for startup warm sync or manual trigger.
        """
        try:
            summary = await self._ingestion_service.sync_once()
            self._stats.cycles_run += 1
            self._stats.last_status = "success"
            self._stats.last_error = None

            logger.info(
                "[AutoIndexService] Sync cycle complete added=%s updated=%s deleted=%s skipped=%s",
                summary.added,
                summary.updated,
                summary.deleted,
                summary.skipped,
            )
        except Exception as exc:
            self._stats.cycles_run += 1
            self._stats.last_status = "failed"
            self._stats.last_error = str(exc)
            logger.exception("[AutoIndexService] Sync cycle failed: %s", str(exc))

    async def _run_loop(self) -> None:
        while self._running:
            await self.run_once()
            await asyncio.sleep(self._interval_seconds)
