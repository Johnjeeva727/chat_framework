"""
app/domain/services/user_seed_service.py
─────────────────────────────────────────
B1 — Remove manual password hash insertion.
 
Responsibility
──────────────
At backend startup (called from lifespan.py, after the DB pool is ready),
scan every row in the users table. Any row whose password_hash does NOT
start with the bcrypt version prefix '$2b$' is treated as plain text and
is hashed in-place using bcrypt cost=12.
 
Design decisions
────────────────
1. Idempotent — safe to call on every startup.
   Already-hashed rows (starting with '$2b$') are skipped with zero DB writes.
 
2. Fail-fast — if hashing or the DB write fails, we raise so lifespan.py
   refuses to finish startup. A backend with unhashed passwords must never
   accept login requests.
 
3. No secrets in SQL — the SQL schema stores plain-text passwords only as a
   one-time bootstrap value on a fresh volume. This service replaces them
   before any external request can reach the auth service.
 
4. Single responsibility — this file does nothing except seed passwords.
   It has no opinion about JWTs, sessions, or Redis.
"""
from __future__ import annotations
 
import logging
 
import bcrypt
 
from app.infrastructure.db.postgres_client import get_db_conn
 
logger = logging.getLogger(__name__)
 
# bcrypt version prefix — every valid hash starts with this
_BCRYPT_PREFIX = "$2b$"
 
 
async def hash_plain_text_passwords() -> None:
    """
    Scan the users table and bcrypt-hash any row that still holds
    a plain-text password.
 
    Called once during lifespan startup (step 4.5), after the asyncpg
    pool is ready and before Redis / auth warmup.
 
    Raises on any DB or hashing error so that the backend refuses to
    start rather than silently serving broken logins.
    """
    # ── 1. Fetch all users (id + emp_id + current password_hash) ──────────
    async with get_db_conn() as conn:
        rows = await conn.fetch(
            "SELECT id, emp_id, password_hash FROM users"
        )
 
    # ── 2. Filter to only rows that need hashing ───────────────────────────
    needs_hashing = [
        r for r in rows
        if not r["password_hash"].startswith(_BCRYPT_PREFIX)
    ]
 
    if not needs_hashing:
        logger.info(
            "user_seed: all passwords already hashed — nothing to do",
            extra={"total_users": len(rows)},
        )
        return
 
    logger.info(
        "user_seed: plain-text passwords detected, hashing now",
        extra={
            "total_users": len(rows),
            "needs_hashing": len(needs_hashing),
        },
    )
 
    # ── 3. Hash each plain-text password and write it back ─────────────────
    for row in needs_hashing:
        plain_password: str = row["password_hash"]   # stored temporarily as plain text
 
        # bcrypt.hashpw is CPU-bound but fast enough at startup for 6–100 users.
        # For large employee imports in future phases, consider running this in
        # asyncio.get_event_loop().run_in_executor(None, bcrypt.hashpw, ...)
        hashed: str = bcrypt.hashpw(
            plain_password.encode("utf-8"),
            bcrypt.gensalt(rounds=12),
        ).decode("utf-8")
 
        async with get_db_conn() as conn:
            await conn.execute(
                """
                UPDATE users
                SET    password_hash = $1,
                       updated_at    = NOW()
                WHERE  id = $2
                """,
                hashed,
                row["id"],
            )
 
        logger.info(
            "user_seed: hashed password",
            extra={"emp_id": row["emp_id"]},
        )
 
    logger.info(
        "user_seed: completed — all passwords are now bcrypt hashes",
        extra={"hashed_count": len(needs_hashing)},
    )
 