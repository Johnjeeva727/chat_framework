"""
domain/auth/auth_service.py
────────────────────────────
Business logic for authentication.

Responsibilities
────────────────
login()
  1. Look up user by emp_id OR email (case-insensitive)
  2. Verify bcrypt password
  3. Generate session_id (backend-owned, not browser)
  4. Create JWT via TokenProvider (swappable)
  5. Write session record to PostgreSQL (audit)
  6. Seed Redis with session context (hot cache)
  7. Seed / update user_memory stats in PostgreSQL
  8. Return LoginResult to the route handler

logout()
  1. Validate JWT → extract session_id
  2. Mark session inactive in PostgreSQL
  3. Delete session keys from Redis

Nothing in this file knows about HTTP — it is pure domain logic.
"""
from __future__ import annotations

import secrets
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Optional

import bcrypt

from app.infrastructure.db.postgres_client import get_db_conn
from app.infrastructure.auth.token_provider import TokenProvider, TokenPayload, TokenExpiredError, TokenInvalidError

logger = logging.getLogger(__name__)


@dataclass
class LoginResult:
    access_token: str
    token_type:   str
    session_id:   str
    expires_in:   int           # seconds
    user: dict                  # safe user dict sent to frontend


class AuthenticationError(Exception):
    """Bad credentials."""


class SessionNotFoundError(Exception):
    """Session does not exist or is already inactive."""


def _generate_session_id() -> str:
    """
    Backend-generated session ID.
    Format: sess_<timestamp_b36>_<16 random hex chars>
    Matches the format frontend used to generate — now backend owns it.
    """
    ts   = format(int(time.time()), 'x')          # hex timestamp
    rand = secrets.token_hex(8)                    # 16 hex chars
    return f"sess_{ts}_{rand}"


class AuthService:
    def __init__(
        self,
        token_provider: TokenProvider,
        redis_client=None,
        session_ttl_seconds: int = 86400,
        user_memory_ttl_seconds: int = 7776000,
    ):
        self._tokens     = token_provider
        self._redis      = redis_client
        self._session_ttl = session_ttl_seconds
        self._user_memory_ttl = user_memory_ttl_seconds

    # ── LOGIN ─────────────────────────────────────────────────────────────

    async def login(self, identifier: str, password: str) -> LoginResult:
        """
        Authenticate by emp_id OR email + password.
        Returns LoginResult on success, raises AuthenticationError on failure.
        """
        identifier = identifier.strip().lower()

        async with get_db_conn() as conn:
            # 1. Fetch user (emp_id match or email match, case-insensitive)
            row = await conn.fetchrow(
                """
                SELECT id, org_id, emp_id, email, password_hash, full_name,
                       department, designation, band, role, status, is_active
                FROM users                          -- ✅ was: hr_users
                WHERE (LOWER(emp_id) = $1 OR LOWER(email) = $1)
                  AND is_active = TRUE
                """,
                identifier,
            )

        if not row:
            logger.warning("login_failed_user_not_found", extra={"identifier": identifier})
            raise AuthenticationError("Invalid Employee ID / Email or Password.")

        # 2. Verify bcrypt password
        # 2. Verify bcrypt password
        try:
            password_ok = bcrypt.checkpw(
                password.encode("utf-8"),
                row["password_hash"].encode("utf-8"),
            )
        except ValueError:
            logger.error("login_invalid_hash_in_db", extra={"emp_id": row["emp_id"]})
            raise AuthenticationError("Invalid Employee ID / Email or Password.")
        
        if not password_ok:
            logger.warning("login_failed_wrong_password", extra={"emp_id": row["emp_id"]})
            raise AuthenticationError("Invalid Employee ID / Email or Password.")

        # 3. Generate session_id (backend owns this)
        session_id = _generate_session_id()
        user_id    = str(row["id"])

        # 4. Create JWT
        access_token, jti = self._tokens.create_access_token(
            user_id=     user_id,
            org_id=      row["org_id"],
            emp_id=      row["emp_id"],
            email=       row["email"],
            full_name=   row["full_name"],
            department=  row["department"] or "",
            designation= row["designation"] or "",
            band=        row["band"],
            role=        row["role"],
            status=      row["status"] or "active",
            session_id=  session_id,
        )

        now        = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=self._session_ttl)

        async with get_db_conn() as conn:
            # 5. Write session record to PostgreSQL
            await conn.execute(
                """
                INSERT INTO user_sessions
                    (session_id, user_id, org_id, emp_id, email, full_name,
                     department, designation, role, status, jwt_jti,
                     is_active, created_at, last_active_at, expires_at)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,TRUE,$12,$12,$13)
                """,
                session_id, row["id"], row["org_id"], row["emp_id"], row["email"],
                row["full_name"], row["department"], row["designation"],
                row["role"], row["status"] or "active", jti, now, expires_at,
            )

            # 7. Update user_memory stats (total_sessions++)
            await conn.execute(
                """
                INSERT INTO user_memory (user_id, emp_id, total_sessions, last_session_id, last_active_at)
                VALUES ($1, $2, 1, $3, $4)
                ON CONFLICT (user_id) DO UPDATE
                SET total_sessions  = user_memory.total_sessions + 1,
                    last_session_id = EXCLUDED.last_session_id,
                    last_active_at  = EXCLUDED.last_active_at,
                    expires_at      = NOW() + ($5 * INTERVAL '1 second')
                """,
                row["id"], row["emp_id"], session_id, now, self._user_memory_ttl,
            )

        # 6. Seed Redis with session context (hot cache)
        await self._seed_redis_session(session_id, row, user_id, expires_at)

        logger.info(
            "login_success",
            extra={
                "emp_id":     row["emp_id"],
                "session_id": session_id,
                "provider":   self._tokens.get_provider_name(),
            },
        )

        safe_user = {
            "userId":      user_id,
            "orgId":       row["org_id"],
            "empId":       row["emp_id"],
            "email":       row["email"],
            "fullName":    row["full_name"],
            "department":  row["department"] or "",
            "designation": row["designation"] or "",
            "band":        row["band"],
            "role":        row["role"],
            "status":      row["status"] or "active",
            "sessionId":   session_id,
            "loginTime":   now.isoformat(),
        }

        return LoginResult(
            access_token=access_token,
            token_type="bearer",
            session_id=session_id,
            expires_in=self._session_ttl,
            user=safe_user,
        )

    # ── LOGOUT ────────────────────────────────────────────────────────────

    async def logout(self, session_id: str) -> None:
        """Mark session inactive in PostgreSQL and evict from Redis."""
        async with get_db_conn() as conn:
            result = await conn.execute(
                """
                UPDATE user_sessions
                SET is_active = FALSE, logged_out_at = NOW()
                WHERE session_id = $1 AND is_active = TRUE
                """,
                session_id,
            )

        if result == "UPDATE 0":
            logger.warning("logout_session_not_found", extra={"session_id": session_id})
            raise SessionNotFoundError(f"Session {session_id} not found or already logged out.")

        # Evict from Redis
        if self._redis:
            try:
                await self._redis.delete(f"session:{session_id}")
                await self._redis.delete(f"session_memory:{session_id}")
                logger.info("redis_session_evicted", extra={"session_id": session_id})
            except Exception:
                logger.exception("redis_eviction_failed", extra={"session_id": session_id})

        logger.info("logout_success", extra={"session_id": session_id})

    # ── TOUCH SESSION (extend TTL on activity) ────────────────────────────

    async def touch_session(self, session_id: str) -> None:
        """
        Extend session TTL on each /chat request (sliding window).
        Called by auth middleware after successful token validation.
        Fire-and-forget — failures are logged but not raised.
        """
        try:
            new_expires = datetime.now(timezone.utc) + timedelta(seconds=self._session_ttl)
            async with get_db_conn() as conn:
                await conn.execute(
                    """
                    UPDATE user_sessions
                    SET last_active_at = NOW(), expires_at = $1
                    WHERE session_id = $2 AND is_active = TRUE
                    """,
                    new_expires, session_id,
                )
            if self._redis:
                await self._redis.expire(f"session:{session_id}", self._session_ttl)
        except Exception:
            logger.exception("touch_session_failed", extra={"session_id": session_id})

    # ── INTERNAL ──────────────────────────────────────────────────────────

    async def _seed_redis_session(self, session_id: str, row, user_id: str, expires_at: datetime) -> None:
        """
        Write session context to Redis so every /chat request can validate
        and load user context without hitting PostgreSQL.
        """
        if not self._redis:
            return
        try:
            import json
            session_data = {
                "user_id":     user_id,
                "org_id":      row["org_id"],
                "emp_id":      row["emp_id"],
                "email":       row["email"],
                "full_name":   row["full_name"],
                "department":  row["department"] or "",
                "designation": row["designation"] or "",
                "role":        row["role"],
                "status":      row["status"] or "active",
                "session_id":  session_id,
            }
            await self._redis.set(
                f"session:{session_id}",
                json.dumps(session_data),
                ttl_seconds=self._session_ttl,
            )
            # Initialise empty conversation_history in Redis
            await self._redis.set(
                f"session_memory:{session_id}",
                json.dumps({"conversation_history": [], "turn_count": 0}),
                ttl_seconds=self._session_ttl,
            )
            logger.debug("redis_session_seeded", extra={"session_id": session_id})
        except Exception:
            logger.exception("redis_session_seed_failed", extra={"session_id": session_id})
