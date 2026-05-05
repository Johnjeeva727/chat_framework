from __future__ import annotations

import logging

from app.infrastructure.db.postgres_client import get_db_conn

logger = logging.getLogger(__name__)


class ArchiveCleanupService:
    async def run_cleanup(self) -> dict[str, int]:
        async with get_db_conn() as conn:
            row = await conn.fetchrow("SELECT * FROM archive_and_purge_expired()")

        result = {
            "archived_sessions": int(row["archived_sessions"] or 0),
            "archived_user_mem": int(row["archived_user_mem"] or 0),
            "archived_chats": int(row["archived_chats"] or 0),
            "purged_audit": int(row["purged_audit"] or 0),
        }

        logger.info("archive_cleanup_completed", extra=result)
        return result
