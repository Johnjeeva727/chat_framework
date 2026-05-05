"""
infrastructure/db/postgres_client.py
──────────────────────────────────────
Async PostgreSQL client backed by an asyncpg connection pool.
One pool shared for the entire app lifetime (created in lifespan.py).

Usage
─────
from app.infrastructure.db.postgres_client import get_db_pool, get_db_conn

pool = await get_db_pool(dsn)          # call once at startup
async with get_db_conn() as conn:      # use anywhere
    row = await conn.fetchrow("SELECT ...")
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

import asyncpg

logger = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None


async def create_db_pool(dsn: str, min_size: int = 2, max_size: int = 10) -> asyncpg.Pool:
    """Create the global connection pool. Call once in lifespan startup."""
    global _pool
    _pool = await asyncpg.create_pool(
        dsn,
        min_size=min_size,
        max_size=max_size,
        command_timeout=30,
        statement_cache_size=100,
    )
    logger.info("postgres_pool_created", extra={"min": min_size, "max": max_size})
    return _pool


async def close_db_pool() -> None:
    """Close the pool. Call in lifespan shutdown."""
    global _pool
    if _pool:
        await _pool.close()
        _pool = None
        logger.info("postgres_pool_closed")


@asynccontextmanager
async def get_db_conn() -> AsyncGenerator[asyncpg.Connection, None]:
    """Async context manager — acquires a connection from the pool."""
    if _pool is None:
        raise RuntimeError(
            "Database pool not initialised. "
            "Ensure create_db_pool() is called in lifespan startup."
        )
    async with _pool.acquire() as conn:
        yield conn


def get_pool() -> asyncpg.Pool:
    """Direct pool access for cases that need it (e.g. bulk copy)."""
    if _pool is None:
        raise RuntimeError("Database pool not initialised.")
    return _pool
